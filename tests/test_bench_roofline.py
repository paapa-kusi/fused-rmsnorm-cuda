import builtins
from contextlib import contextmanager
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, call, patch

from production import bench_roofline as bench


class PlanTest(unittest.TestCase):
    def test_default_and_explicit_plan_are_stdlib_only(self):
        path = Path(bench.__file__)
        probe = (
            "import runpy,sys; sys.modules['torch']=None; "
            f"runpy.run_path({str(path)!r}, run_name='__main__')"
        )
        default = subprocess.check_output([sys.executable, "-B", "-c", probe], text=True)
        explicit = subprocess.check_output(
            [sys.executable, "-B", str(path), "--print-plan"], text=True
        )
        self.assertEqual(json.loads(default), json.loads(explicit))
        plan = json.loads(default)
        self.assertEqual(
            {(case["rows"], case["width"]) for case in plan["matrix"]},
            {(r, w) for r in (1, 16, 128, 1024, 4096) for w in (4096, 8192)},
        )
        self.assertEqual(plan["modes"], ["eager", "graph"])
        self.assertEqual(plan["timing"]["timing_processes_per_invocation"], 1)
        self.assertEqual(plan["dtype"], "float16")
        self.assertEqual(plan["epsilon"], 1e-5)
        self.assertEqual(plan["native_bfloat16"]["status"], "unsupported")
        self.assertGreaterEqual(plan["timing"]["rounds_per_mode_and_shape"], 100)
        self.assertGreater(plan["timing"]["eviction_buffer_bytes"], 4 * 2**20)
        self.assertEqual(plan["device"]["physical_peak_gb_s"], 448)
        self.assertEqual(plan["roofline"]["status"], "unmeasured")
        self.assertEqual(plan["roofline"]["replay_mode"], {"eager": "application", "graph": "kernel"})

    def test_t4_plan_preserves_matrix_and_uses_device_specific_roofline(self):
        t4, rtx = bench.plan("t4"), bench.plan("rtx2070")
        self.assertNotEqual(t4["protocol"], rtx["protocol"])
        self.assertEqual(t4["matrix"], rtx["matrix"])
        self.assertEqual(t4["device"], {
            "name": "Tesla T4", "capability": (7, 5), "visible_devices": 1,
            "supported_hosts": ["Linux"], "l2_bytes": 4 * 2**20,
            "physical_peak_gb_s": 320,
        })

    def test_vendored_build_receipt_matches_pinned_sources(self):
        from bench.third_party.vllm_rmsnorm.check import REVISION, verify_sources

        path = bench.ROOT.parent / "evidence/vllm-sm75-linux-build-2026-12-07/build-receipt.json"
        receipt = json.loads(path.read_text())
        self.assertEqual(receipt["upstream_commit"], REVISION)
        self.assertEqual(receipt["upstream_sha256"], verify_sources())
        self.assertEqual(receipt["binding_sha256"], bench.sha256(bench.VLLM_VENDOR / "binding.cpp"))
        self.assertEqual(receipt["validation_sha256"], bench.sha256(bench.VLLM_VENDOR / "check.py"))
        self.assertTrue(receipt["build_and_load_completed"])
        self.assertFalse(receipt["cuda_execution"])
        self.assertTrue(receipt["cubin"].endswith(".sm_75.cubin"))

    def test_vendored_arm_requires_t4_before_creating_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            with self.assertRaisesRegex(bench.GuardError, "Linux Tesla T4"):
                bench.run_live(output, [bench.VLLM_VENDOR_ARM], None, False)
            self.assertFalse(output.exists())

    def test_vendored_arm_fails_closed_on_smoke_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            helper = MagicMock()
            helper.build.return_value = (MagicMock(), {})
            helper.smoke.return_value = [{"mode": "graph", "rounded_gate": False}]
            with (patch.object(bench.importlib.util, "spec_from_file_location"),
                  patch.object(bench.importlib.util, "module_from_spec", return_value=helper)):
                with self.assertRaisesRegex(bench.GuardError, "failed rounded"):
                    bench.optional_arms(None, None, [bench.VLLM_VENDOR_ARM], output, None)
            self.assertEqual(json.loads((output / "vllm-vendored-parity.json").read_text()),
                             helper.smoke.return_value)

    def test_payload_estimate_and_unique_live_bytes_are_distinct(self):
        small = bench.footprint(128, 4096)
        self.assertEqual(small["live_tensor_bytes"], 4 * 128 * 4096 + 2 * 4096)
        self.assertEqual(small["logical_interface_bytes"], 8 * 128 * 4096 + 2 * 4096)
        self.assertFalse(small["exceeds_l2"])
        self.assertTrue(bench.footprint(128, 8192)["exceeds_l2"])

    def test_cli_output_directory_must_be_fresh(self):
        with tempfile.TemporaryDirectory() as output:
            res = subprocess.run(
                [sys.executable, "-B", str(Path(bench.__file__)), "--run", "--output", output],
                capture_output=True,
                text=True,
            )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("already exists", res.stderr)

    def test_summaries_keep_unresolved_event_observations(self):
        rows = [
            {"case": 0, "mode": "graph", "method": "custom_split",
             **bench.event_reading(value)}
            for value in [0, .2, .31, 2, 4]
        ]
        group, = bench.summarize(rows)
        self.assertEqual(group["samples"], 5)
        self.assertEqual(group["unresolved"], 3)
        self.assertIsNone(group["p50_us"])
        self.assertEqual(group["p95_us"], 4)
        self.assertIsNone(group["estimated_interface_gb_s_at_p50"])

    def test_ncu_counters_require_expected_target_and_units(self):
        header = '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
        def target(i):
            return (
                f'{i},"fixture","dram__bytes_read.sum","byte","500"\n'
                f'{i},"fixture","dram__bytes_write.sum","byte","500"\n'
                f'{i},"fixture","gpu__time_duration.sum","nsecond","2000"\n'
                f'{i},"fixture","sm__cycles_elapsed.avg.per_second","cycle/second","1000000000"\n'
            )

        eager = bench.parse_ncu(header + target(0) + target(1), expected_targets=2)
        self.assertEqual(eager["dram_bytes"], 2000)
        self.assertAlmostEqual(eager["achieved_dram_gb_s"], 0.5)
        self.assertEqual(eager["achieved_sm_clock_mhz_by_target"], [1000, 1000])
        with self.assertRaisesRegex(ValueError, "expected 1 profiled"):
            bench.parse_ncu(header + target(0) + target(1), expected_targets=1)
        with self.assertRaisesRegex(ValueError, "unit"):
            bench.parse_ncu((header + target(0)).replace('"nsecond"', '"mystery"'), 1)

    def test_both_ncu_schemas_preserve_full_counter_receipt(self):
        names = {"9": " void <unnamed>::add_residual(const __half*, __half*, int) ",
                 "2": "rms<(bool)0>(__half*, __half*, __half const*, int, float)"}
        units = ("Kbyte", "byte", "usecond", "Mcycle/second")
        long_rows = [["ID", "Kernel Name", "Metric Name", "Metric Unit", "Metric Value"]]
        wide_rows = [["ID", "Kernel Name", *bench.METRICS], ["", "", *units]]
        for identifier, name in names.items():
            values = (1, 500, 2, 900 + int(identifier))
            wide_rows.append([identifier, name, *values])
            long_rows.extend([identifier, name, metric, unit, value]
                             for metric, unit, value in zip(bench.METRICS, units, values))
        expected = {"dram_bytes": 3000.0, "active_duration_ns": 4000.0, "achieved_dram_gb_s": 0.75,
                    "achieved_sm_clock_mhz_by_target": [909.0, 902.0], "target_metrics_csv_ids": ["9", "2"],
                    "target_kernel_names": names}
        for rows in (long_rows, wide_rows):
            with self.subTest(header=rows[0]):
                report = io.StringIO()
                csv.writer(report).writerows(rows)
                self.assertEqual(bench.parse_ncu(report.getvalue(), 2,
                                                 expected_kernel_names=("rms<false>", "add_residual")), expected)

    def test_canary_detects_both_contract_violations(self):
        x, r, weight = bench.CANARY
        expected_r, expected_x = bench.canary_expected()
        self.assertTrue(any(a + b != ar for a, b, ar in zip(x, r, expected_r)))
        self.assertNotEqual(expected_x, bench.canary_expected(round_normalized=True)[1])
        self.assertNotEqual(expected_x, bench.canary_expected(round_residual=False)[1])


    def test_nsight_raw_page_with_columns_per_metric(self):
        header = ",".join(("ID", "Kernel Name", *bench.METRICS))
        fixture = (
            "==PROF== fixture only\n" + header + "\n"
            + ",,byte,byte,nsecond,cycle/nsecond\n"
            + "1,vector_rms,500,500,2000,1.25\n"
        )
        metrics = bench.parse_ncu(fixture, expected_targets=1)
        self.assertEqual(metrics["active_duration_ns"], 2000)
        self.assertEqual(metrics["achieved_sm_clock_mhz_by_target"], [1250])

    def test_nsight_2025_raw_page_units(self):
        fixture = io.StringIO()
        csv.writer(fixture).writerows([
            ("ID", "Kernel Name", *bench.METRICS),
            ("", "", "byte", "byte", "ns", "hz"),
            ("0", "void <unnamed>::vector_rms<8192>(__half *, __half *, const __half *, float)", "2,000", "4,000", "3,000", "1,250,000,000"),
        ])
        metrics = bench.parse_ncu(fixture.getvalue(), 1, expected_kernel_names=("vector_rms<8192>",))
        self.assertEqual(metrics["active_duration_ns"], 3000)
        self.assertEqual(metrics["achieved_dram_gb_s"], 2)
        self.assertEqual(metrics["achieved_sm_clock_mhz_by_target"], [1250])

    def test_one_sample_places_reset_and_eviction_before_the_start_event(self):
        calls = MagicMock()
        case = object.__new__(bench.Case)
        case.reset = calls.reset
        case.eviction = calls.eviction
        case.stream = calls.stream
        calls.start.elapsed_time.return_value = 0.005
        row = case.sample(calls.action, calls.start, calls.end)
        self.assertEqual(
            calls.mock_calls,
            [call.reset(), call.eviction.add_(1), call.stream.synchronize(),
             call.start.record(calls.stream), call.action(), call.end.record(calls.stream),
             call.end.synchronize(), call.start.elapsed_time(calls.end)],
        )
        self.assertEqual(row, {"event_us": 5.0, "event_status": "resolved"})

    def test_framework_parity_failure_excludes_both_modes_without_substitution(self):
        torch, state = MagicMock(), MagicMock()
        state.inputs.return_value = {"fixture": "simulated input fingerprint"}
        state.verify_seed.return_value = {"selected_variant": None, "residual_exact": True}
        state.verify_canary.side_effect = [None, None, None, bench.ParityError("wrong FP16 rounding")]
        state.sample.return_value = bench.event_reading(5)
        arms = dict.fromkeys(("custom_split", "torch_native"), MagicMock())
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(bench, "Case", return_value=state),
            patch.object(bench, "SHAPES", ((1, 4096),)),
            patch.object(bench, "ROUNDS", 2),
        ):
            output = Path(temp)
            summary, exclusions = bench.run_timings(torch, output, arms, {})
            records = [json.loads(line) for line in (output / "timings.jsonl").read_text().splitlines()]
        self.assertEqual(len(records), 4)
        self.assertEqual({row["method"] for row in summary}, {"custom_split"})
        self.assertEqual({row["mode"] for row in records}, {"eager", "graph"})
        self.assertEqual(exclusions[0]["failed_mode"], "graph")
        self.assertEqual(exclusions[0]["reason"], "wrong FP16 rounding")

    def test_nsight_rejects_wrong_specialization_and_nonbijective_targets(self):
        header = ("ID", "Kernel Name", "Metric Name", "Metric Unit", "Metric Value")

        def report(*names):
            result = io.StringIO()
            writer = csv.writer(result)
            writer.writerow(header)
            for index, name in enumerate(names):
                for metric, unit in zip(bench.METRICS, ("byte", "byte", "nsecond", "cycle/second")):
                    writer.writerow((index, name, metric, unit, 1000))
            return result.getvalue()

        expected = ("add_residual", "rms<false>")
        valid = report(
            "void <unnamed>::add_residual(const __half *, __half *, int)",
            "void (anonymous namespace)::rms<(bool)0>(__half *, __half *, const __half *, int, float)",
        )
        self.assertEqual(bench.parse_ncu(valid, 2, expected_kernel_names=expected)["dram_bytes"], 4000)
        for names, kernels in [
            (("add_residual(const __half*, __half*, int)",
              "rms<true>(__half*, __half*, const __half*, int, float)"), expected),
            (("add_residual_rms<false>(__half*, __half*, const __half*, int, float)",
              "totally_unrelated"), expected),
            (("add_residual(const __half*, __half*, int)",
              "rms<false>(__half*, __half*, const __half*, int, float)", "unrelated"), expected),
            (("rms<false>(__half*, __half*, const __half*, int, float)",) * 2, expected),
            (("vector_rms<8192>(__half*, __half*, const __half*, float)",), ("vector_rms<4096>",)),
            (("other_namespace::rms<false>(__half*, __half*, const __half*, int, float)",), ("rms<false>",)),
        ]:
            with self.subTest(names=names):
                with self.assertRaisesRegex(ValueError, "identity"):
                    bench.parse_ncu(report(*names), len(names), expected_kernel_names=kernels)
        self.assertEqual(
            bench.parse_ncu(report("void <unnamed>::vector_rms<(int)8192>(__half*, __half*, const __half*, float)"), 1,
                            expected_kernel_names=("vector_rms<8192>",))["dram_bytes"],
            2000,
        )

    def test_optional_dispatch_can_be_excluded_only_after_stream_recovery(self):
        torch, state = self.timing_fixture()
        state.capture.side_effect = [state.replay, RuntimeError("CUDA error: operation not permitted when stream is capturing")]
        eligibility = {"vllm_cuda": {"status": "preflight_passed"}}
        arms = dict.fromkeys(("custom_split", "vllm_cuda"), MagicMock())
        with self.timing_scope(state) as output:
            summary, exclusions = bench.run_timings(torch, output, arms, eligibility)
        self.assertEqual({group["method"] for group in summary}, {"custom_split"})
        self.assertEqual(exclusions[0]["failed_mode"], "graph")
        self.assertEqual(exclusions[0]["reason"], "CUDA error: operation not permitted when stream is capturing")
        self.assertEqual(eligibility["vllm_cuda"]["shape_eligibility"], exclusions)
        state.recover_stream.assert_called_once_with()

    def test_graph_refusal_with_pytorch_footer_preserves_mandatory_timings(self):
        primary = "CUDA error: operation not permitted when stream is capturing"
        footer = ("\nCUDA kernel errors might be asynchronously reported at some other API call, "
                  "so the stacktrace below might be incorrect.\nFor debugging consider passing CUDA_LAUNCH_BLOCKING=1")
        known = RuntimeError(primary + footer)
        self.assertFalse(bench.optional_backend_error(known, "eager"))
        failures = [
            RuntimeError("CUDA error: invalid argument" + footer),
            RuntimeError(primary + "\nadditional backend failure" + footer),
            RuntimeError(primary + footer + "\nadditional backend failure"),
        ]
        if sys.version_info >= (3, 11):
            failures.append(builtins.ExceptionGroup("capture", [known, RuntimeError("unknown device failure")]))
        for error in [known, *failures]:
            with self.subTest(error=str(error)):
                torch, state = self.timing_fixture()
                state.capture.side_effect = [state.replay, error]
                arms = dict.fromkeys(("custom_split", "vllm_cuda"), MagicMock())
                eligibility = {"vllm_cuda": {"status": "preflight_passed"}}
                with self.timing_scope(state) as output:
                    if error is known:
                        summary, exclusions = bench.run_timings(torch, output, arms, eligibility)
                        self.assertEqual({(row["method"], row["mode"]) for row in summary},
                                         {("custom_split", mode) for mode in bench.MODES})
                        self.assertEqual(exclusions[0]["reason"], str(error))
                        state.recover_stream.assert_called_once_with()
                    else:
                        with self.assertRaisesRegex(RuntimeError, "vllm_cuda, graph"):
                            bench.run_timings(torch, output, arms, eligibility)
                        state.recover_stream.assert_not_called()

    def test_optional_eligibility_is_written_only_after_both_modes_pass(self):
        torch, state = self.timing_fixture()
        eligibility = {"vllm_cuda": {"status": "preflight_passed"}}
        arms = dict.fromkeys(("custom_split", "vllm_cuda"), MagicMock())
        with self.timing_scope(state) as output:
            log = output / "arm-shape-eligibility.jsonl"
            state.verify_canary.side_effect = lambda _: self.assertFalse(log.exists())
            summary, exclusions = bench.run_timings(torch, output, arms, eligibility)
            checks = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual(exclusions, [])
        self.assertEqual(checks, eligibility["vllm_cuda"]["shape_eligibility"])
        self.assertEqual(checks[0]["status"], "eligible_in_both_modes")
        self.assertEqual({(x["method"], x["mode"]) for x in summary},
                         {(arm, mode) for arm in arms for mode in bench.MODES})

    def test_optional_sticky_cuda_and_failed_stream_recovery_abort(self):
        for failure, recovery, needle in [
            ("CUDA error: an illegal memory access was encountered", None, "illegal memory access"),
            ("CUDA error: operation not permitted when stream is capturing", RuntimeError("context is destroyed"),
             "context is destroyed"),
        ]:
            with self.subTest(failure=failure):
                torch, state = self.timing_fixture()
                state.capture.side_effect = [state.replay, RuntimeError(failure)]
                state.recover_stream.side_effect = recovery
                with self.timing_scope(state) as output:
                    with self.assertRaisesRegex(RuntimeError, needle):
                        bench.run_timings(torch, output, dict.fromkeys(("custom_split", "vllm_cuda"), MagicMock()),
                                          {"vllm_cuda": {"status": "preflight_passed"}})
                    self.assertFalse((output / "parity-exclusions.jsonl").exists())
                self.assertEqual(state.recover_stream.call_count, int(recovery is not None))

    def test_raw_row_is_kept_when_a_later_arm_in_same_round_fails(self):
        torch, state = self.timing_fixture()
        state.sample.side_effect = [bench.event_reading(5), RuntimeError("second arm errored")]
        with self.timing_scope(state) as output:
            with self.assertRaisesRegex(RuntimeError, "case 0.*eager.*round 0.*order 1.*second arm errored"):
                bench.run_timings(torch, output, dict.fromkeys(("custom_split", "torch_native"), MagicMock()), {})
            first, = (output / "timings.jsonl").read_text().splitlines()
            failure, = (output / "timing-failures.jsonl").read_text().splitlines()
        self.assertEqual(json.loads(first)["order"], 0)
        self.assertEqual(json.loads(failure)["order"], 1)

    @staticmethod
    def timing_fixture():
        torch, state = MagicMock(), MagicMock()
        state.inputs.return_value = {"fixture": "simulated input fingerprint"}
        state.verify_seed.return_value = {"selected_variant": None, "residual_exact": True}
        state.sample.return_value = bench.event_reading(5)
        return torch, state

    @staticmethod
    @contextmanager
    def timing_scope(state):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(bench, "Case", return_value=state),
            patch.object(bench, "SHAPES", ((1, 4096),)),
            patch.object(bench, "ROUNDS", 2),
        ):
            yield Path(temp)

    def test_graph_report_without_kernel_membership_stays_raw_and_unverified(self):
        def profiler_fixture(argv, **_):
            if "--version" in argv:
                return 0, "synthetic fixture"
            if "--export" in argv:
                Path(argv[argv.index("--export") + 1]).with_suffix(".ncu-rep").write_bytes(b"fixture")
                return 0, ""
            is_graph = str(argv[argv.index("--import") + 1]).endswith("-graph.ncu-rep")
            name = "Graph 1" if is_graph else "shuffle_rms(__half*, __half*, const __half*, int, float)"
            fields = ",".join(("ID", "Kernel Name", *bench.METRICS))
            return 0, fields + f'\n,,byte,byte,nsecond,cycle/nsecond\n1,"{name}",1000,1000,2000,1\n'

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(bench.shutil, "which", return_value="ncu"),
            patch.object(bench, "command", side_effect=profiler_fixture),
            patch.object(bench, "SHAPES", ((128, 8192),)),
            patch.object(bench, "CUSTOM", ("candidate_shuffle",)),
        ):
            profile = bench.run_profiles(Path(temp))
            eager, graph = profile["targets"]
            self.assertTrue((Path(temp) / "ncu" / graph["raw_report"]).is_file())
        self.assertEqual(eager["status"], "counter_verified")
        self.assertEqual(graph["status"], "identity_unverified")
        self.assertNotIn("achieved_dram_gb_s", graph)
        self.assertEqual(profile["status"], "partial")

    def test_ncu_requires_complete_fp16_kernel_signatures(self):
        correct = "void (anonymous namespace)::rms<(bool)0>(__half*, __half*, __half const*, int, float)"
        self.assertEqual(bench.ncu_kernel_identity(correct), "rms<false>")
        for name in (
            "rms<false>(double)",
            "rms<false>",
            "rms<false>(__half*, __half*, __half*, int, float)",
            "rms<false>(float*, __half*, const __half*, int, float)",
            "vector_rms<4096>(__half*, __half*, const __half*, int, float)",
            "add_residual(__half*, const __half*, int)",
        ):
            with self.subTest(name=name):
                self.assertIsNone(bench.ncu_kernel_identity(name))

    def test_long_ncu_report_counts_target_with_only_unrequested_metrics(self):
        result = io.StringIO()
        writer = csv.writer(result)
        writer.writerow(("ID", "Kernel Name", "Metric Name", "Metric Unit", "Metric Value"))
        for metric, unit in zip(bench.METRICS, ("byte", "byte", "nsecond", "cycle/second")):
            writer.writerow((1, "shuffle_rms(__half*, __half*, const __half*, int, float)", metric, unit, 1000))
        writer.writerow((2, "foreign_kernel(float*)", "unrequested_metric", "byte", 1000))
        with self.assertRaisesRegex(ValueError, "expected 1 profiled targets, got 2"):
            bench.parse_ncu(result.getvalue(), 1, expected_kernel_names=("shuffle_rms",))

    def test_optional_backend_wrapper_cannot_hide_unknown_device_error(self):
        compiler_error = type("BackendCompilerFailed", (RuntimeError,), {"__module__": "torch._dynamo.exc"})
        wrapper = compiler_error("compiler backend failed")
        wrapper.__cause__ = RuntimeError("CUDA error: an invalid argument was encountered")
        self.assertFalse(bench.optional_backend_error(wrapper, "eager"))

        torch, state = self.timing_fixture()
        state.capture.side_effect = [state.replay, wrapper]
        with self.timing_scope(state) as output:
            with self.assertRaisesRegex(RuntimeError, "vllm_cuda, graph: compiler backend failed"):
                bench.run_timings(torch, output, dict.fromkeys(("custom_split", "vllm_cuda"), MagicMock()),
                                  {"vllm_cuda": {"status": "preflight_passed"}})
        state.recover_stream.assert_not_called()

        wrapper.__cause__ = RuntimeError("CUDA error: operation not permitted when stream is capturing")
        self.assertTrue(bench.optional_backend_error(wrapper, "graph"))
        self.assertFalse(bench.optional_backend_error(wrapper, "eager"))

    def test_ncu_rejects_overflow_after_unit_scaling_aggregation_and_division(self):
        fields = ",".join(("ID", "Kernel Name", *bench.METRICS))
        for unit_row, measurements, diagnostic in [
            ("Gbyte,byte,nsecond,cycle/second", "1e308,1,1,1e9", "normalized"),
            ("byte,byte,nsecond,cycle/second", "1e308,1e308,1,1e9", "aggregate"),
            ("byte,byte,nsecond,cycle/second", "1e308,1,1e-20,1e9", "throughput"),
        ]:
            with self.subTest(measurements=measurements):
                report = fields + f"\n,,{unit_row}\n1,fixture,{measurements}\n"
                with self.assertRaisesRegex(ValueError, diagnostic):
                    bench.parse_ncu(report, 1)

    def test_ncu_malformed_csv_becomes_a_counter_validation_failure(self):
        with self.assertRaisesRegex(ValueError, "Malformed Nsight Compute CSV"):
            bench.parse_ncu('"' + "1" * (csv.field_size_limit() + 1) + '"\n', 1)

    def test_failed_json_serialization_never_publishes_partial_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            receipt = directory / "receipt.json"
            with self.assertRaises(ValueError):
                bench.write_json(receipt, {"first": "would be published", "last": float("inf")})
            self.assertEqual(list(directory.iterdir()), [])
            bench.write_json(receipt, {"status": "completed"})
            with self.assertRaises(FileExistsError):
                bench.write_json(receipt, {"status": "replacement"})
            self.assertEqual(json.loads(receipt.read_text()), {"status": "completed"})
            self.assertEqual(list(directory.iterdir()), [receipt])

    def test_json_lost_publish_race_preserves_the_winner_only(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            receipt = directory / "receipt.json"

            def publish_winner(_, path):
                Path(path).write_text("another writer won\n")
                raise FileExistsError

            with patch.object(bench.os, "link", side_effect=publish_winner):
                with self.assertRaises(FileExistsError):
                    bench.write_json(receipt, {"status": "completed"})
            self.assertEqual(receipt.read_text(), "another writer won\n")
            self.assertEqual(list(directory.iterdir()), [receipt])

    def test_backend_wrapper_cannot_hide_triton_or_hip_device_error(self):
        compiler_error = type("BackendCompilerFailed", (RuntimeError,), {"__module__": "torch._dynamo.exc"})
        wrapper = compiler_error("backend returned an error")
        for diagnostic in (
            "Triton Error [CUDA]: invalid argument",
            "Triton Error [HIP]: invalid argument",
            "HIP runtime error: invalid argument",
            "hipErrorInvalidValue",
        ):
            with self.subTest(diagnostic=diagnostic):
                wrapper.__context__ = RuntimeError(diagnostic)
                self.assertFalse(bench.optional_backend_error(wrapper, "graph"))
        wrapper.__context__ = RuntimeError("Triton Error [CUDA]: operation not permitted when stream is capturing")
        self.assertTrue(bench.optional_backend_error(wrapper, "graph"))

    def test_ncu_wide_csv_requires_rectangular_unique_identified_data(self):
        fields = ",".join(("ID", "Kernel Name", *bench.METRICS))
        units = ",,byte,byte,nsecond,cycle/second"
        valid_row = '1,fixture,"1,000",1000,2000,1e9'
        valid = f"{fields}\n{units}\n{valid_row}\n"
        self.assertEqual(bench.parse_ncu(valid, 1)["dram_bytes"], 2000)
        for report, diagnostic in (
            (valid + ",hidden,2000,1000,2000,1e9\n", "target ID"),
            (f"{fields}\n{units}\n{valid_row},trailing\n", "ragged"),
            (f"{fields}\n{units}\n1,fixture,1000\n", "ragged"),
            (f"{fields},{bench.METRICS[0]}\n{units},byte\n{valid_row},1234\n", "duplicate"),
            (valid.replace('"1,000"', '"1,,000"'), "invalid Nsight Compute value"),
        ):
            with self.subTest(diagnostic=diagnostic):
                with self.assertRaisesRegex(ValueError, diagnostic):
                    bench.parse_ncu(report, 1)

    def test_long_target_metadata_must_be_complete_and_consistent(self):
        for field in ("Process ID", "Context", "Stream", "Device ID", "Launch ID"):
            for changed in ("foreign", ""):
                with self.subTest(field=field, changed=changed):
                    report = io.StringIO()
                    writer = csv.writer(report)
                    writer.writerow(("ID", "Kernel Name", field, "Metric Name", "Metric Unit", "Metric Value"))
                    for i, (metric, unit) in enumerate(zip(bench.METRICS, ("byte", "byte", "nsecond", "cycle/second"))):
                        writer.writerow((1, "fixture", changed if i == 2 else "local", metric, unit, 1))
                    with self.assertRaisesRegex(ValueError, "identity"):
                        bench.parse_ncu(report.getvalue(), 1)

    def test_hybrid_schema_is_ambiguous(self):
        header = ",".join(("ID", "Kernel Name", "Metric Name", "Metric Unit", "Metric Value", *bench.METRICS))
        report = header + "\n,,,,,byte,byte,nsecond,cycle/second\n1,k,other,byte,999,1,1,1,1\n"
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            bench.parse_ncu(report, 1)

    def test_each_target_requires_positive_duration_and_unsigned_counters(self):
        header = ",".join(("ID", "Kernel Name", *bench.METRICS)) + "\n,,byte,byte,nsecond,cycle/second\n"
        for invalid in ("1,k,1,1,0,1", "1,k,-1e-999,1,1,1"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                bench.parse_ncu(header + invalid + "\n2,k,1,1,1,1\n", 2)

    def test_driver_returned_error_blocks_compiler_exclusion(self):
        wrapper = type("BackendCompilerFailed", (RuntimeError,), {"__module__": "torch._dynamo.exc"})("backend")
        wrapper.__cause__ = RuntimeError("CUDA driver returned error 1")
        self.assertFalse(bench.optional_backend_error(wrapper, "eager"))

    @unittest.skipUnless(sys.version_info >= (3, 11), "exception groups require Python 3.11")
    def test_nested_exception_group_blocks_compiler_exclusion(self):
        wrapper = type("BackendCompilerFailed", (RuntimeError,), {"__module__": "torch._dynamo.exc"})("backend")
        child = builtins.ExceptionGroup("device work", [RuntimeError("CUDA error: invalid argument")])
        wrapper.__cause__ = builtins.ExceptionGroup("compile work", [ImportError("optional backend missing"), child])
        self.assertFalse(bench.optional_backend_error(wrapper, "eager"))

    def test_backend_requires_an_identified_optional_failure(self):
        compiler_error = type("BackendCompilerFailed", (RuntimeError,), {"__module__": "torch._dynamo.exc"})
        for mode in ("eager", "graph"):
            for leaf in (
                compiler_error("backend failed"),
                RuntimeError("CUDA error: operation failed due to a previous error during capture"),
                RuntimeError("unrelated failure: operation not permitted when stream is capturing"),
            ):
                with self.subTest(mode=mode, diagnostic=str(leaf)):
                    self.assertFalse(bench.optional_backend_error(leaf, mode))
            wrapper = compiler_error("backend failed")
            wrapper.__cause__ = RuntimeError("unclassified failure")
            with self.subTest(mode=mode):
                self.assertFalse(bench.optional_backend_error(wrapper, mode))
            for leaf in (ImportError("dependency missing"), NotImplementedError("no implementation")):
                wrapper = compiler_error("backend failed")
                wrapper.__cause__ = leaf
                with self.subTest(mode=mode, leaf=type(leaf)):
                    self.assertTrue(bench.optional_backend_error(wrapper, mode))

    @unittest.skipUnless(sys.version_info >= (3, 11), "exception groups require Python 3.11")
    def test_optional_group_member_cannot_mask_any_unknown_runtime_leaf(self):
        compiler_error = type("BackendCompilerFailed", (RuntimeError,), {"__module__": "torch._dynamo.exc"})
        for diagnostic in (
            "cuLaunchKernel failed with error 1", "Error in cuGraphLaunch: invalid value",
            "unclassified problem from a future backend",
        ):
            wrapper = compiler_error("backend")
            wrapper.__cause__ = builtins.ExceptionGroup("compiler", [
                builtins.ExceptionGroup("execution", [RuntimeError(diagnostic)]), ImportError("optional backend missing"),
            ])
            for mode in ("eager", "graph"):
                with self.subTest(diagnostic=diagnostic, mode=mode):
                    self.assertFalse(bench.optional_backend_error(wrapper, mode))

    def test_split_targets_share_execution_context(self):
        report = ",".join(("ID", "Kernel Name", "Process ID", *bench.METRICS))
        report += "\n,,,byte,byte,nsecond,cycle/second\n1,first,123,1,1,1,1\n2,second,234,1,1,1,1\n"
        with self.assertRaisesRegex(ValueError, "execution context"):
            bench.parse_ncu(report, 2)

    def test_unnumbered_device_diagnostic_blocks_compiler_exclusion(self):
        wrapper = type("BackendCompilerFailed", (RuntimeError,), {"__module__": "torch._dynamo.exc"})("backend")
        wrapper.__cause__ = RuntimeError("CUDA driver call failed with status 1")
        self.assertFalse(bench.optional_backend_error(wrapper, "graph"))
