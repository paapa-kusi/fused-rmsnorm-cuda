"""CPU unit tests for the standalone L4 SM89 vendored vLLM comparison script."""

import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

from bench import l4_vllm_standalone as standalone

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "bench/l4_vllm_standalone.py"


def _append_jsonl_fixture(path, rows):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write("".join(json.dumps(r) + "\n" for r in rows))


def _fake_runner_module(tmp_root):
    runner = MagicMock()
    runner.DEVICES = {"l4": ("NVIDIA L4", "nvidia-l4-fp16-rmsnorm-roofline-v1", 300, ("Linux",))}
    runner.SHAPES = standalone.SHAPES
    runner.MODES = ("eager", "graph")
    runner.CUSTOM = ("custom_split", "custom_fused", "candidate_shuffle", "candidate_vector")
    runner.BUILD_NAMES = {
        "kernel.cu": "rmsnorm_roofline_baseline",
        "kernel_candidate.cu": "rmsnorm_roofline_candidate",
    }
    runner.EPSILON = 1e-5
    runner.SEED = 207575
    runner.plan.return_value = {"protocol": "nvidia-l4-fp16-rmsnorm-roofline-v1", "dtype": "float16"}
    runner.source_hashes.return_value = {"bench_roofline.py": "abc", "kernel.cu": "def", "kernel_candidate.cu": "ghi"}
    runner.utc_now.return_value = "2026-12-09T00:00:00+00:00"
    runner.write_json.side_effect = lambda path, val: Path(path).write_text(json.dumps(val, indent=2) + "\n")
    runner.append_jsonl.side_effect = _append_jsonl_fixture
    runner.eviction_bytes.return_value = 192 * 2**20
    runner.telemetry.return_value = {"status": "unavailable", "reason": "test fixture"}
    runner.require_device.return_value = (MagicMock(), {"name": "NVIDIA L4", "capability": [8, 9]})
    runner.require_toolchain.return_value = {
        "nvcc": "/usr/local/cuda/bin/nvcc",
        "nvcc_version": "Cuda compilation tools, release 13.0, V13.0.88",
        "host_compiler": "/usr/bin/c++",
        "host_compiler_version": "c++ 13.3.0",
        "ninja": "/usr/bin/ninja",
        "ninja_version": "1.12.1",
    }
    runner_path = tmp_root / "production/bench_roofline.py"
    runner_path.parent.mkdir(parents=True, exist_ok=True)
    runner_path.write_text("# fixture runner\nDEVICES = {'l4': ('NVIDIA L4', 'p', 300, ('Linux',))}\n")
    return runner, runner_path


def _fake_torch(registered_before=False, registered_after=True):
    torch = MagicMock()
    torch.__version__ = "2.14.1+cu130"
    torch.version.cuda = "13.0"
    torch.version.git_version = "fixture-git"
    torch._C._dispatch_has_kernel_for_dispatch_key.side_effect = [registered_before, registered_after]
    torch.ops.rmsnorm_vllm_0201_sm75.fused_add_rms_norm.default = MagicMock()
    return torch


class StandalonePlanAndCliTest(unittest.TestCase):
    def test_missing_operator_is_distinct_from_dispatch_failure(self):
        torch = _fake_torch(RuntimeError(f"operator {standalone.VLLM_OP_QUALIFIED} does not exist"),
                            RuntimeError("dispatcher unavailable"))
        self.assertFalse(standalone._has_cuda_kernel(torch))
        with self.assertRaisesRegex(RuntimeError, "dispatcher unavailable"):
            standalone._has_cuda_kernel(torch)

    def test_live_loader_refuses_unpinned_source_before_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fake_runner_module(root)
            with patch.object(standalone, "load_module") as load:
                with self.assertRaisesRegex(standalone.StandaloneGuardError, "pinned"):
                    standalone.load_runner(root, require_pin=True)
                load.assert_not_called()

    def test_requires_cubin_inspector_and_default_batch_dispatch(self):
        with patch.object(standalone.shutil, "which", return_value=None):
            with self.assertRaisesRegex(standalone.StandaloneGuardError, "cuobjdump is required"):
                standalone._require_cuobjdump({"nvcc": "/cuda/bin/nvcc"})
        with patch.dict(os.environ, {"VLLM_BATCH_INVARIANT": "1"}):
            with self.assertRaisesRegex(standalone.StandaloneGuardError, "VLLM_BATCH_INVARIANT"):
                standalone._assert_vllm_wheel_unused()

    def test_summary_rejects_a_timed_arm_without_parity_in_both_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            summary = [{"case": 9, "method": standalone.ARM_NAME, "mode": "eager"}]
            with self.assertRaisesRegex(standalone.StandaloneGuardError, "timing.*parity"):
                standalone._validate_timed_cases(path, summary, [9])

    def test_print_plan_is_stdlib_only_and_distinguishes_sm89_source_build(self):
        probe = (
            "import runpy,sys; sys.modules['torch']=None; "
            f"runpy.run_path({str(SCRIPT)!r}, run_name='__main__')"
        )
        default_out = subprocess.check_output([sys.executable, "-B", "-c", probe], text=True)
        one_shape_out = subprocess.check_output(
            [sys.executable, "-B", str(SCRIPT), "--print-plan", "--cases", "9"], text=True
        )
        plan = json.loads(default_out)
        one_plan = json.loads(one_shape_out)
        self.assertEqual(plan["protocol"], "nvidia-l4-fp16-vllm-vendored-sm89-v1")
        self.assertEqual(plan["arm_label"], "vllm_vendored_sm89")
        self.assertEqual(plan["build_name"], "rmsnorm_vllm_0201_sm89")
        self.assertEqual(plan["build_origin"], "vendored_v0.20.1_source_sm89")
        self.assertFalse(plan["vllm_wheel_install_permitted"])
        self.assertIn("-gencode=arch=compute_89,code=sm_89", plan["cuda_flags_vllm_sm89"])
        self.assertFalse(any("sm_75" in flag for flag in plan["cuda_flags_vllm_sm89"]))
        self.assertEqual(len(plan["selected_cases"]), 10)
        self.assertEqual(one_plan["selected_cases"], [{"case": 9, "rows": 4096, "width": 8192}])
        self.assertIn("bench/third_party/vllm_rmsnorm/binding.cpp", plan["source_sha256"])
        self.assertIn("bench/third_party/vllm_rmsnorm/upstream/csrc/layernorm_kernels.cu", plan["source_sha256"])

    def test_print_plan_with_runner_root_loads_l4_runner_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner_root = Path(tmp)
            runner_file = runner_root / "production/bench_roofline.py"
            runner_file.parent.mkdir(parents=True)
            runner_file.write_text(
                "DEVICES = {'l4': ('NVIDIA L4', 'nvidia-l4-fp16-rmsnorm-roofline-v1', 300, ('Linux',))}\n"
                "def source_hashes(): return {'bench_roofline.py': 'fixture'}\n"
                "def plan(target, storage): return {'protocol': 'nvidia-l4-fp16-rmsnorm-roofline-v1', 'target': target, 'dtype': storage}\n"
            )
            out = subprocess.check_output(
                [sys.executable, "-B", str(SCRIPT), "--print-plan", "--runner-root", str(runner_root)], text=True
            )
        plan = json.loads(out)
        self.assertEqual(plan["runner"]["runner_root"], str(runner_root.resolve()))
        self.assertEqual(plan["runner_plan"]["target"], "l4")

    def test_published_base_without_l4_target_fails_closed_for_runtime_check(self):
        res = subprocess.run(
            [sys.executable, "-B", str(SCRIPT), "--check-runtime"],
            capture_output=True, text=True,
        )
        self.assertEqual(res.returncode, 2)
        self.assertIn("does not match pinned L4 runner", res.stderr)

    def test_rejects_existing_output_and_invalid_cases(self):
        with tempfile.TemporaryDirectory() as existing:
            res = subprocess.run(
                [sys.executable, "-B", str(SCRIPT), "--run", "--output", existing],
                capture_output=True, text=True,
            )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("already exists", res.stderr)
        for bad in ([-1], [10], [9, 9]):
            with self.assertRaises(standalone.StandaloneGuardError):
                standalone.parse_cases(bad)


class StandaloneBuildAndTimingTest(unittest.TestCase):
    def test_build_vllm_sm89_verifies_registration_cubin_and_digests(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            runner, runner_path = _fake_runner_module(tmp_path / "runner")
            output = tmp_path / "out"
            output.mkdir()
            fake_so = output / "vllm-vendored-sm89-build/rmsnorm_vllm_0201_sm89.so"
            torch = _fake_torch(registered_before=False, registered_after=True)
            runner.require_device.return_value = (torch, {"name": "NVIDIA L4"})

            def fake_load(**kwargs):
                fake_so.write_bytes(b"ELF-sm89-fixture")
                return str(fake_so)

            def fake_command(argv, output=None, **_):
                return 0, "ELF file    1: rmsnorm_vllm_0201_sm89.1.sm_89.cubin\n"

            runner.command.side_effect = fake_command
            fake_ext = types.ModuleType("torch.utils.cpp_extension")
            fake_ext.include_paths = lambda: [str(tmp_path / "inc")]
            fake_ext.load = fake_load
            with (
                patch.object(standalone, "load_runner", return_value=(tmp_path / "runner", runner, runner_path)),
                patch.object(standalone.shutil, "which", return_value="/usr/local/cuda/bin/cuobjdump"),
                patch.dict(sys.modules, {"torch": torch, "torch.utils": types.ModuleType("torch.utils"),
                                         "torch.utils.cpp_extension": fake_ext}),
                patch.object(standalone, "load_vllm_check") as mock_check_loader,
            ):
                vllm_check = MagicMock()
                vllm_check.REVISION = "132765e3560659ff63ebd236203672e991b70e08"
                vllm_check.verify_sources.return_value = {"csrc/layernorm_kernels.cu": "abc"}
                mock_check_loader.return_value = vllm_check
                identity = standalone.build_vllm_sm89(output, tmp_path / "runner")

            module_json = json.loads((output / "vllm-vendored-sm89-build/module.json").read_text())
            self.assertEqual(identity, module_json)
            self.assertEqual(identity["build_name"], "rmsnorm_vllm_0201_sm89")
            self.assertEqual(identity["build_origin"], "vendored_v0.20.1_source_sm89")
            self.assertFalse(identity["wheel_vllm_0201_used"])
            self.assertTrue(identity["registered_cuda_kernel"])
            self.assertIn("-gencode=arch=compute_89,code=sm_89", identity["cuda_flags"])
            self.assertEqual(identity["binary_sha256"], hashlib.sha256(b"ELF-sm89-fixture").hexdigest())
            self.assertEqual(identity["cuobjdump_elf"], ["ELF file    1: rmsnorm_vllm_0201_sm89.1.sm_89.cubin"])

    def test_build_rejects_sm75_cubin_and_preregistered_op(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            runner, runner_path = _fake_runner_module(tmp_path / "runner")
            output = tmp_path / "out"
            output.mkdir()
            torch_pre = _fake_torch(registered_before=True, registered_after=True)
            fake_ext = types.ModuleType("torch.utils.cpp_extension")
            fake_ext.include_paths = lambda: []
            fake_ext.load = MagicMock()
            vllm_check = MagicMock()
            vllm_check.verify_sources.return_value = {"csrc/layernorm_kernels.cu": "abc"}
            with (
                patch.object(standalone, "load_runner", return_value=(tmp_path / "runner", runner, runner_path)),
                patch.object(standalone, "load_vllm_check", return_value=vllm_check),
                patch.dict(sys.modules, {"torch": torch_pre, "torch.utils": types.ModuleType("torch.utils"),
                                         "torch.utils.cpp_extension": fake_ext}),
            ):
                with self.assertRaisesRegex(standalone.StandaloneGuardError, "already registered"):
                    standalone.build_vllm_sm89(output, tmp_path / "runner")

            torch_sm75 = _fake_torch(registered_before=False, registered_after=True)
            fake_so = output / "vllm-vendored-sm89-build/rmsnorm_vllm_0201_sm89.so"
            fake_ext.load = lambda **kwargs: (fake_so.write_bytes(b"ELF-sm75"), str(fake_so))[1]
            runner.command.return_value = (0, "ELF file    1: rmsnorm_vllm_0201_sm75.1.sm_75.cubin\n")
            with (
                patch.object(standalone, "load_runner", return_value=(tmp_path / "runner", runner, runner_path)),
                patch.object(standalone, "load_vllm_check", return_value=vllm_check),
                patch.object(standalone.shutil, "which", return_value="/usr/local/cuda/bin/cuobjdump"),
                patch.dict(sys.modules, {"torch": torch_sm75, "torch.utils": types.ModuleType("torch.utils"),
                                         "torch.utils.cpp_extension": fake_ext}),
            ):
                with self.assertRaisesRegex(standalone.StandaloneGuardError, "sm_75"):
                    standalone.build_vllm_sm89(output, tmp_path / "runner")

    def test_load_and_verify_fails_closed_on_smoke_parity_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            build_dir = output / "vllm-vendored-sm89-build"
            build_dir.mkdir()
            binary = build_dir / "rmsnorm_vllm_0201_sm89.so"
            binary.write_bytes(b"so-bytes")
            (build_dir / "module.json").write_text(json.dumps({
                "build_name": "rmsnorm_vllm_0201_sm89",
                "binary": str(binary),
                "binary_sha256": standalone.sha256(binary),
            }))
            torch = _fake_torch(registered_before=False, registered_after=True)
            runner, _ = _fake_runner_module(Path(tmp) / "runner")
            vllm_check = MagicMock()
            vllm_check.smoke.return_value = [{"mode": "graph", "rounded_gate": False}]
            with self.assertRaisesRegex(standalone.StandaloneGuardError, "failed rounded eager/graph parity"):
                standalone.load_and_verify_vllm_sm89(torch, output, runner, vllm_check)
            self.assertEqual(
                json.loads((output / "vllm-vendored-sm89-parity.json").read_text()),
                [{"mode": "graph", "rounded_gate": False}],
            )

    def test_run_live_one_shape_writes_distinguished_receipt_and_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            runner, runner_path = _fake_runner_module(tmp_path / "runner")
            torch = _fake_torch(registered_before=False, registered_after=True)
            runner.require_device.return_value = (torch, {"name": "NVIDIA L4", "capability": [8, 9]})
            runner.custom_arms.return_value = {
                "custom_split": MagicMock(), "custom_fused": MagicMock(),
                "candidate_shuffle": MagicMock(), "candidate_vector": MagicMock(),
            }
            state = MagicMock()
            state.inputs.return_value = {"x": "hx", "r": "hr", "w": "hw"}
            runner.Case.return_value = state
            runner._verified_actions.return_value = {
                "eager": {m: MagicMock() for m in (*runner.CUSTOM, "torch_native", standalone.ARM_NAME)},
                "graph": {m: MagicMock() for m in (*runner.CUSTOM, "torch_native", standalone.ARM_NAME)},
            }

            def fake_samples(case, identity, actions, stream, start, end, out, log):
                rows = []
                for mode in ("eager", "graph"):
                    for method in actions[mode]:
                        row = {**identity, "mode": mode, "round": 0, "order": 0, "method": method, "event_us": 100.0}
                        log.write(json.dumps(row) + "\n")
                        rows.append(row)
                return rows

            runner._case_samples.side_effect = fake_samples
            runner.summarize.side_effect = lambda records: [
                {"case": r["case"], "mode": r["mode"], "method": r["method"], "samples": 1, "unresolved": 0,
                 "p50_us": 100.0, "p95_us": 100.0, "p99_us": 100.0, "estimated_interface_gb_s_at_p50": 2684.5}
                for r in records
            ]

            output = tmp_path / "run"

            def fake_build_cmds(argv, output=None, **_):
                if "--_build-vllm-sm89" in argv:
                    bdir = output
                    bdir.mkdir(exist_ok=True)
                    so = bdir / "rmsnorm_vllm_0201_sm89.so"
                    so.write_bytes(b"sm89-so")
                    (bdir / "module.json").write_text(json.dumps({
                        "build_name": "rmsnorm_vllm_0201_sm89",
                        "binary": str(so),
                        "binary_sha256": standalone.sha256(so),
                    }))
                return 0, ""

            runner.command.side_effect = fake_build_cmds
            vllm_check = MagicMock()
            vllm_check.REVISION = "132765e3560659ff63ebd236203672e991b70e08"
            vllm_check.verify_sources.return_value = {"csrc/layernorm_kernels.cu": "abc"}
            vllm_check.smoke.return_value = [{"mode": "eager", "rounded_gate": True}, {"mode": "graph", "rounded_gate": True}]

            def fake_verified(case, identity, arms, eligibility, out, exclusions):
                _append_jsonl_fixture(out / "parity.jsonl", [{"case": identity["case"], "method": standalone.ARM_NAME, "mode": mode}
                                                           for mode in ("eager", "graph")])
                return runner._verified_actions.return_value

            runner._verified_actions.side_effect = fake_verified
            with (
                patch.object(standalone, "load_runner", return_value=(tmp_path / "runner", runner, runner_path)),
                patch.object(standalone, "load_vllm_check", return_value=vllm_check),
                patch.object(standalone, "installed_vllm_version", return_value=None),
            ):
                receipt = standalone.run_live(output, tmp_path / "runner", [9])

            self.assertEqual(receipt["protocol"], "nvidia-l4-fp16-vllm-vendored-sm89-v1")
            self.assertEqual(receipt["build_origin"], "vendored_v0.20.1_source_sm89")
            self.assertFalse(receipt["vllm_wheel_imported"])
            self.assertEqual(receipt["selected_cases"], [9])
            self.assertEqual(receipt["arm_eligibility"][standalone.ARM_NAME]["status"], "evaluated")
            runner.Case.assert_called_once()
            self.assertEqual(runner.Case.call_args.args[1:4], (9, 4096, 8192))
            with (output / "summary.csv").open(encoding="utf-8") as stream:
                csv_rows = list(csv.DictReader(stream))
            methods = {row["method"]: row["build_origin"] for row in csv_rows}
            self.assertEqual(methods["vllm_vendored_sm89"], "vendored_v0.20.1_source_sm89")
            self.assertEqual(methods["candidate_vector"], f"project_custom_sm89@{standalone.EXPECTED_RUNNER_REV}")
            self.assertEqual(methods["torch_native"], "pytorch_runtime_native")
            self.assertNotIn("vllm_cuda", methods)

    def test_run_live_ten_shapes_delegates_to_runner_run_timings(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            runner, runner_path = _fake_runner_module(tmp_path / "runner")
            torch = _fake_torch(registered_before=False, registered_after=True)
            runner.require_device.return_value = (torch, {"name": "NVIDIA L4", "capability": [8, 9]})
            runner.custom_arms.return_value = {m: MagicMock() for m in runner.CUSTOM}
            runner.run_timings.return_value = ([], [])
            output = tmp_path / "run10"

            def fake_build(argv, output=None, **_):
                if "--_build-vllm-sm89" in argv:
                    output.mkdir(exist_ok=True)
                    so = output / "rmsnorm_vllm_0201_sm89.so"
                    so.write_bytes(b"sm89-so")
                    (output / "module.json").write_text(json.dumps({
                        "build_name": "rmsnorm_vllm_0201_sm89",
                        "binary": str(so),
                        "binary_sha256": standalone.sha256(so),
                    }))
                return 0, ""

            runner.command.side_effect = fake_build
            vllm_check = MagicMock()
            vllm_check.REVISION = "132765e3560659ff63ebd236203672e991b70e08"
            vllm_check.verify_sources.return_value = {"csrc/layernorm_kernels.cu": "abc"}
            vllm_check.smoke.return_value = [{"mode": "eager", "rounded_gate": True}]
            with (
                patch.object(standalone, "load_runner", return_value=(tmp_path / "runner", runner, runner_path)),
                patch.object(standalone, "load_vllm_check", return_value=vllm_check),
            ):
                receipt = standalone.run_live(output, tmp_path / "runner", list(range(10)))
            runner.run_timings.assert_called_once()
            self.assertEqual(runner.run_timings.call_args.kwargs, {"target": "l4", "storage": "float16"})
            self.assertEqual(receipt["selected_cases"], list(range(10)))
            self.assertEqual(receipt["status"], "incomplete")
            self.assertEqual(receipt["arm_eligibility"][standalone.ARM_NAME]["status"], "excluded_all_shapes")
