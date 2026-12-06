"""Protocol tests for the RTX 2070 (sm_75) FP16 comparator preflight.

Stdlib only: no torch import, CUDA call, network or GPU. Every timing value below is a
fabricated fixture, not a measurement; the plan itself is a dry run, not a result.
"""
from contextlib import contextmanager, nullcontext
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "production" / "compare_sm75.py"
spec = importlib.util.spec_from_file_location("compare_sm75", SCRIPT)
sm75 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sm75)

GOOD = {"system": "Windows", "device_count": 1, "name": "NVIDIA GeForce RTX 2070",
        "capability": [7, 5], "torch": "fixture", "torch_cuda": "12.8", "cuda_available": True,
        "rms_norm_callable": True}


def cli(*args, facts=None, block_torch=False):
    """Run the CLI in an isolated interpreter; optionally make `import torch` fail."""
    if block_torch:
        command = [sys.executable, "-B", "-I", "-c",
                   "import sys, runpy; sys.modules['torch'] = None; "
                   "p = sys.argv[1]; sys.argv = sys.argv[1:]; runpy.run_path(p, run_name='__main__')",
                   str(SCRIPT), *args]
    else:
        command = [sys.executable, "-B", "-I", str(SCRIPT), *args]
    return subprocess.run(command, capture_output=True, text=True, cwd=ROOT)


def fixture_records():
    return [{"case": case, "mode": mode, "round": rd, "order": pos, "method": method,
             "us_per_call": 1.0 + pos}
            for case in range(len(sm75.shapes())) for mode in sm75.MODES
            for rd in range(sm75.ROUNDS) for pos, method in enumerate(sm75.order(case, mode, rd))]


class NumericContractTest(unittest.TestCase):
    X, R, W, EPS = (0.5, 1.0, 2.0), (2.0 ** -10,) * 3, (0.3, 1.1, 1.7), 1e-5

    def test_frozen_tolerances(self):
        self.assertEqual(sm75.EPSILON, 1e-5)
        self.assertEqual(sm75.TOLERANCE, {"residual": "exact", "output_atol": 0.002, "output_rtol": 0.001,
                                           "reference": "finite FP64 normalization of the FP16 residual"})

    def test_synthetic_width3_exact_values(self):
        out = sm75.reference(self.X, self.R, self.W, self.EPS)
        self.assertEqual(out["residual"], (0.5009765625, 1.0009765625, 2.0))
        self.assertEqual(out["output"], (0.11358642578125, 0.83203125, 2.5703125))
        self.assertEqual(out["weights"], (0.300048828125, 1.099609375, 1.7001953125))

    def test_detects_omitted_residual_rounding(self):
        bad = sm75.reference(self.X, self.R, self.W, self.EPS, mutation="omit_residual_rounding")
        good = sm75.reference(self.X, self.R, self.W, self.EPS)
        self.assertNotEqual(bad["residual"], good["residual"])  # 2 + 2^-10 is an FP16 tie, RNE gives 2.0
        self.assertNotEqual(bad["output"], good["output"])
        self.assertFalse(sm75.residual_matches(bad["residual"], good["residual"]))

    def test_detects_premature_rounding_of_normalized_values(self):
        bad = sm75.reference(self.X, self.R, self.W, self.EPS, mutation="round_normalized_before_weight")
        good = sm75.reference(self.X, self.R, self.W, self.EPS)
        self.assertEqual(bad["residual"], good["residual"])
        self.assertNotEqual(bad["output"], good["output"])

    def test_fp16_rne_helper_ties_to_even(self):
        self.assertEqual(sm75.fp16(2.0 + 2.0 ** -10), 2.0)       # tie, even mantissa below
        self.assertEqual(sm75.fp16(1.0 + 3 * 2.0 ** -11), 1.0 + 2.0 ** -9)  # tie, rounds up to even

    def test_output_tolerance_boundaries(self):
        ref = [1.0, -4.0]
        bound = [0.002 + 0.001 * abs(v) for v in ref]
        self.assertTrue(sm75.output_within_tolerance([v + b for v, b in zip(ref, bound)], ref))
        self.assertFalse(sm75.output_within_tolerance([1.0 + bound[0] * 1.01, -4.0], ref))
        self.assertFalse(sm75.output_within_tolerance([float("nan"), -4.0], ref))
        self.assertFalse(sm75.output_within_tolerance([float("inf"), -4.0], ref))
        with self.assertRaises(ValueError):
            sm75.output_within_tolerance([1.0], ref)

    def test_non_finite_reference_is_rejected(self):
        with self.assertRaises(ValueError):
            sm75.reference((float("inf"), 1.0), (0.0, 0.0), (1.0, 1.0), 1e-5)
        with self.assertRaises(ValueError):
            sm75.reference((1.0,), (0.0,), (1.0,), 0.0)


class PlanTest(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads(json.dumps(sm75.plan()))

    def test_cli_plan_matches_function_and_is_stdlib_only(self):
        result = cli("--print-plan")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), self.plan)
        probe = subprocess.run([sys.executable, "-B", "-I", "-c",
                                "import sys, runpy; sys.modules['torch'] = None;"
                                f"runpy.run_path({str(SCRIPT)!r}, run_name='compare_sm75'); print('ok')"],
                               capture_output=True, text=True)
        self.assertEqual(probe.stdout.strip(), "ok", probe.stderr)

    def test_frozen_device_and_numeric_contract(self):
        p = self.plan
        self.assertEqual(p["required_device"], {"name": "NVIDIA GeForce RTX 2070", "capability": [7, 5],
                                                "arch": "sm_75", "system": "Windows", "device_count": 1})
        self.assertEqual(p["dtype"], "float16")
        self.assertEqual(p["epsilon"], 1e-5)
        self.assertEqual(p["tensors"], {"x": "independent contiguous float16", "r": "independent contiguous float16",
                                        "w": "contiguous float16 weight"})
        self.assertEqual(p["mutations"], ["r", "x"])
        c = p["contract"]
        self.assertIn("fp16 round-to-nearest-even", c["residual"])
        self.assertIn("before FP32 sum-of-squares", c["residual"])
        self.assertIn("float32", c["sum_of_squares"])
        self.assertIn("final output rounded once to float16", c["output"])
        self.assertEqual(p["tolerance"]["residual"], "exact")
        self.assertEqual(p["synthetic_check"]["expected_output"], [0.11358642578125, 0.83203125, 2.5703125])
        self.assertEqual(p["synthetic_check"]["mutations_detected"],
                         ["omit_residual_rounding", "round_normalized_before_weight"])

    def test_native_baseline_and_dispatch_claim(self):
        b = self.plan["native_baseline"]
        self.assertEqual(b["name"], "torch_native")
        self.assertEqual(b["statements"], ["r.add_(x)",
                                           "x.copy_(torch.nn.functional.rms_norm(r, (x.shape[-1],), weight=w, eps=eps))"])
        self.assertTrue(b["copy_in_timed_region"])
        self.assertEqual(b["fused_dispatch_claim"], "unverified: requires a dispatch trace on the installed runtime")
        self.assertEqual(self.plan["methods"], ["torch_native", "custom_split", "custom_fused"])

    def test_controls_and_historical_cub(self):
        p = self.plan
        self.assertEqual(p["paired_controls"], ["custom_split", "custom_fused"])
        self.assertNotIn("cub", json.dumps(p["methods"]).lower())
        cub = p["cub"]
        self.assertEqual(cub["historical"]["status"], "archived separate-process evidence, not paired with this run")
        self.assertEqual(cub["future_control"], "fresh same-process CUB control: not implemented")
        failed = p["historical_failed_gate"]
        self.assertEqual(failed["floor"], 0.95)
        self.assertEqual(failed["outcome"], "failed in both modes; dispatch policy not promoted")

    def test_shapes_and_holdout(self):
        shapes = [(s["rows"], s["width"], s["role"]) for s in sm75.shapes()]
        self.assertEqual(shapes, [(1, 4096, "archived-reproduction"), (16, 4096, "archived-reproduction"),
                                  (128, 4096, "archived-reproduction"), (7, 4097, "fresh-holdout")])
        self.assertEqual(self.plan["holdout_check"]["status"], "passed")

    def test_methodology_is_reproducible_and_not_timed_in_p0(self):
        t = self.plan["timing"]
        self.assertFalse(t["performed_in_p0"])
        self.assertEqual(self.plan["measurement_status"], "dry run: no measurements, no GPU, no torch")
        for key in ("seed", "warmups_per_method_mode", "rounds", "calls_per_sample", "events", "synchronization",
                    "ordering", "quantiles", "modes", "graph_policy"):
            self.assertIn(key, t)
        self.assertEqual(t["quantiles"], {"definition": "nearest-rank", "reported": [0.5, 0.9, 0.95]})
        self.assertEqual(t["modes"], ["eager", "graph"])
        self.assertIn("never pooled", t["graph_policy"])
        self.assertIn("copy", t["timed_region"])
        self.assertIn("allocations intrinsic to the native PyTorch operator", t["timed_region"])
        self.assertIn("harness allocations", t["timed_region"])
        self.assertEqual(self.plan["staged_commands"]["run"]["implemented"], True)

    def test_staged_commands_cover_only_present_features(self):
        staged = self.plan["staged_commands"]
        for name in ("print_plan", "check_holdout", "inventory", "check_runtime", "tests"):
            self.assertTrue(staged[name]["implemented"], name)
            self.assertIn("compare_sm75.py" if name != "tests" else "unittest", staged[name]["windows"])
        self.assertEqual(staged["check_runtime"]["touches_cuda"], True)
        self.assertEqual(staged["inventory"]["touches_cuda"], False)
        self.assertIn("never run by the test suite", staged["run"]["note"])
        self.assertTrue(staged["verify_report"]["implemented"])


class HoldoutTest(unittest.TestCase):
    def test_known_matrix_has_twelve_rtx2070_csvs_plus_l4(self):
        files = [f for d in sm75.KNOWN_MATRIX["rtx2070"] for f in d["csv"]]
        self.assertEqual(len(files), 12)
        self.assertEqual(len({f["path"] for f in files}), 12)
        for f in files:
            self.assertRegex(f["sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(len(sm75.KNOWN_MATRIX["l4"]["shapes"]), 10)
        self.assertFalse(sm75.KNOWN_MATRIX["l4"]["measured"])

    def test_fresh_shape_absent_and_reproduction_present(self):
        report = sm75.check_holdout(sm75.shapes())
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["fresh"], [[7, 4097]])
        self.assertNotIn("fp32-rmsnorm-v1", report["known_sources"])
        self.assertEqual(report["reproduction"], [[1, 4096], [16, 4096], [128, 4096]])

    def test_collision_and_unknown_reproduction_fail(self):
        with self.assertRaisesRegex(ValueError, r"fresh-holdout shape 16x4096 is already in the known matrix"):
            sm75.check_holdout([{"rows": 16, "width": 4096, "role": "fresh-holdout"}])
        with self.assertRaisesRegex(ValueError, r"archived-reproduction shape 7x4097 is not in the known matrix"):
            sm75.check_holdout([{"rows": 7, "width": 4097, "role": "archived-reproduction"}])
        with self.assertRaisesRegex(ValueError, "unknown shape role"):
            sm75.check_holdout([{"rows": 7, "width": 4097, "role": "other"}])

    def test_in_repo_archive_hashes_and_shapes_match_embedded_provenance(self):
        report = sm75.verify_archive(ROOT)
        checked = [f for f in report["files"] if f["status"] == "verified"]
        self.assertEqual(len(checked), 6)  # the six committed CSVs; six more are embedded hashes only
        self.assertEqual(sum(f["status"] == "embedded-only" for f in report["files"]), 6)
        self.assertTrue(all(f["shapes_match"] for f in checked))

    def test_missing_committed_csv_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, r"required committed CSV is missing: evidence/rtx2070-2026-12-03/timings-1.csv"):
                sm75.verify_archive(Path(d))
            for entry in sm75.KNOWN_MATRIX["rtx2070"]:
                if entry["in_repo"]:
                    for f in entry["csv"]:
                        dst = Path(d) / f["path"]
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_bytes((ROOT / f["path"]).read_bytes())
            # all in_repo files present; absent CUB/dispatch data is explicitly embedded-only
            report = sm75.verify_archive(Path(d))
            self.assertEqual([f["status"] for f in report["files"]].count("embedded-only"), 6)
            (Path(d) / sm75.KNOWN_MATRIX["rtx2070"][1]["csv"][2]["path"]).unlink()
            with self.assertRaisesRegex(ValueError, "required committed CSV is missing"):
                sm75.verify_archive(Path(d))

    def test_tampered_archive_fails(self):
        with tempfile.TemporaryDirectory() as d:
            for entry in sm75.KNOWN_MATRIX["rtx2070"]:
                for f in entry["csv"]:
                    src = ROOT / f["path"]
                    if src.exists():
                        dst = Path(d) / f["path"]
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_bytes(src.read_bytes())
            victim = Path(d) / "evidence/rtx2070-2026-12-03/timings-1.csv"
            victim.write_text(victim.read_text() + "\n1,1,9,9,fused,1.0\n")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                sm75.verify_archive(Path(d))

    def test_cli_check_holdout_needs_no_archive_checkout(self):
        result = cli("--check-holdout")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["status"], "passed")
        self.assertEqual(sum(f["status"] == "verified" for f in report["provenance"]["files"]), 6)


class StatsTest(unittest.TestCase):
    def test_nearest_rank_percentiles(self):
        values = [5, 1, 4, 2, 3, 10, 9, 8, 7, 6]
        self.assertEqual([sm75.percentile(values, q) for q in (0.5, 0.9, 0.95, 1.0)], [5, 9, 10, 10])
        self.assertEqual(sm75.percentile([7], 0.95), 7)
        with self.assertRaises(ValueError):
            sm75.percentile([], 0.5)
        with self.assertRaises(ValueError):
            sm75.percentile([1], 0)

    def test_records_fail_closed_and_modes_stay_separate(self):
        data = fixture_records()
        sm75.validate_records(reversed(data))
        rows = sm75.summarize(data)
        self.assertEqual(len(rows), len(sm75.shapes()) * 2 * 3)
        for row in rows:
            self.assertEqual(row["samples"], sm75.ROUNDS)
            self.assertLessEqual(row["p50_us"], row["p90_us"])
            self.assertLessEqual(row["p90_us"], row["p95_us"])
        bad_values = [dict(data[0], us_per_call=v) for v in (float("nan"), 0, -1.0)]
        for first in bad_values:
            with self.assertRaises(ValueError):
                sm75.validate_records([first] + data[1:])
        for records in (data[1:], data + data[:1], [dict(data[0], order=-1)] + data[1:]):
            with self.assertRaises(ValueError):
                sm75.validate_records(records)

    def test_order_is_balanced_deterministic_permutation(self):
        for case in range(len(sm75.shapes())):
            for mode in sm75.MODES:
                seen = [tuple(sm75.order(case, mode, rd)) for rd in range(sm75.ROUNDS)]
                self.assertEqual(seen, [tuple(sm75.order(case, mode, rd)) for rd in range(sm75.ROUNDS)])
                self.assertTrue(all(sorted(o) == sorted(sm75.METHODS) for o in seen))
                counts = {o: seen.count(o) for o in set(seen)}
                self.assertEqual(len(counts), 6)
                self.assertEqual(set(counts.values()), {sm75.ROUNDS // 6})
                self.assertEqual({o[0] for o in seen}, set(sm75.METHODS))


class RuntimeGateTest(unittest.TestCase):
    def test_accepts_windows_rtx2070_sm75(self):
        self.assertEqual(sm75.validate_runtime(GOOD)["name"], "NVIDIA GeForce RTX 2070")

    def test_each_wrong_fact_has_an_exact_diagnostic(self):
        expected = {
            "system": ("Linux", "Expected Windows; got Linux."),
            "device_count": (2, "Expected exactly one visible CUDA device; got 2."),
            "name": ("NVIDIA GeForce RTX 2070 SUPER",
                     "Expected NVIDIA GeForce RTX 2070; got NVIDIA GeForce RTX 2070 SUPER."),
            "capability": ([8, 9], "Expected compute capability 7.5 (sm_75); got 8.9."),
            "torch_cuda": (None, "PyTorch has no CUDA build (torch.version.cuda is None)."),
            "cuda_available": (False, "torch.cuda.is_available() is False."),
            "rms_norm_callable": (False, "torch.nn.functional.rms_norm is missing or not callable."),
        }
        for key, (value, message) in expected.items():
            with self.subTest(key):
                with self.assertRaises(sm75.GuardError) as caught:
                    sm75.validate_runtime({**GOOD, key: value})
                self.assertEqual(str(caught.exception), message)

    def test_wrong_name_with_right_capability_fails(self):
        with self.assertRaisesRegex(sm75.GuardError, "Expected NVIDIA GeForce RTX 2070; got NVIDIA GeForce RTX 2080"):
            sm75.validate_runtime({**GOOD, "name": "NVIDIA GeForce RTX 2080"})

    def test_cli_missing_torch_fails_closed_with_exact_message(self):
        result = cli("--check-runtime", block_torch=True)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr, "error: PyTorch is not importable; the sm_75 live guard cannot run "
                                        "and there is no fallback.\n")

    def test_cli_fixture_wrong_gpu_exact_diagnostic(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "facts.json"
            path.write_text(json.dumps({**GOOD, "name": "NVIDIA L4", "capability": [8, 9]}))
            result = cli("--check-runtime", "--fixture-facts", str(path))
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")
            self.assertEqual(result.stderr, "error: Expected NVIDIA GeForce RTX 2070; got NVIDIA L4.\n")
            path.write_text(json.dumps(GOOD))
            ok = cli("--check-runtime", "--fixture-facts", str(path))
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(json.loads(ok.stdout)["source"], "fixture-facts: not hardware evidence")
            self.assertEqual(json.loads(ok.stdout)["verdict"], "synthetic fixture facts, not hardware evidence; "
                             "device metadata guard only; toolchain, extension build and tensor execution unverified")

    def test_inventory_never_imports_torch_or_touches_cuda(self):
        code = ("import sys, runpy; sys.modules['torch'] = None; sys.argv = [%r, '--inventory'];"
                "runpy.run_path(%r, run_name='__main__')" % (str(SCRIPT), str(SCRIPT)))
        result = subprocess.run([sys.executable, "-B", "-I", "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["cuda_calls"], False)
        self.assertEqual(report["torch_imported"], False)
        self.assertIn("not a runtime guard", report["note"])

    def test_run_requires_output_and_fails_closed_before_any_work(self):
        no_output = cli("--run")
        self.assertEqual(no_output.returncode, 2)
        self.assertIn("--run requires --output", no_output.stderr)
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "run.json"
            missing_torch = cli("--run", "--output", str(target), block_torch=True)
            self.assertEqual(missing_torch.returncode, 2)
            self.assertEqual(missing_torch.stderr, "error: PyTorch is not importable; the sm_75 live guard "
                                                   "cannot run and there is no fallback.\n")
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), [])

    def test_output_requires_run_and_refuses_overwrite(self):
        bad = cli("--print-plan", "--output", "x.json")
        self.assertEqual(bad.returncode, 2)
        self.assertIn("error: --output is only valid with --run", bad.stderr)
        with tempfile.NamedTemporaryFile() as existing:
            bad = cli("--run", "--output", existing.name)
            self.assertEqual(bad.returncode, 2)
            self.assertIn("refusing to overwrite an existing report", bad.stderr)

    def test_cli_requires_exactly_one_action(self):
        self.assertEqual(cli().returncode, 2)
        self.assertEqual(cli("--print-plan", "--inventory").returncode, 2)


class RuntimeHardeningTest(unittest.TestCase):
    def test_blank_cuda_version_and_boolean_count_rejected(self):
        for value in ("", "  ", 12):
            with self.subTest(value=value):
                with self.assertRaisesRegex(sm75.GuardError, "torch.version.cuda is blank or not a string"):
                    sm75.validate_runtime({**GOOD, "torch_cuda": value})
        with self.assertRaisesRegex(sm75.GuardError, "Expected exactly one visible CUDA device; got True."):
            sm75.validate_runtime({**GOOD, "device_count": True})
        with self.assertRaisesRegex(sm75.GuardError, "Expected compute capability 7.5"):
            sm75.validate_runtime({**GOOD, "capability": 75})

    def test_nonfinite_reference_rejected(self):
        for bad in (float("inf"), float("nan"), -float("inf")):
            with self.assertRaisesRegex(ValueError, "reference must be finite"):
                sm75.output_within_tolerance([1e30], [bad])

    def test_fixture_facts_errors_are_concise_and_exit_2(self):
        with tempfile.TemporaryDirectory() as d:
            missing = cli("--check-runtime", "--fixture-facts", str(Path(d) / "nope.json"))
            self.assertEqual(missing.returncode, 2)
            self.assertRegex(missing.stderr, r"^error: --fixture-facts cannot be read: .+\n$")
            for text, expected in (("{bad", "error: --fixture-facts is not valid JSON: "),
                                   ("[1]", "error: --fixture-facts must contain a JSON object\n")):
                path = Path(d) / "f.json"
                path.write_text(text)
                result = cli("--check-runtime", "--fixture-facts", str(path))
                self.assertEqual(result.returncode, 2)
                self.assertTrue(result.stderr.startswith(expected), result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertEqual(result.stdout, "")
            path.write_bytes(b"\xff\xfe\x00")
            result = cli("--check-runtime", "--fixture-facts", str(path))
            self.assertEqual(result.returncode, 2)
            self.assertNotIn("Traceback", result.stderr)
            self.assertEqual(cli("--check-runtime", "--fixture-facts", d).returncode, 2)


class ToolchainTest(unittest.TestCase):
    """Mocked discovery and subprocess output only; nothing is compiled or executed."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.home = Path(self.folder.name) / "cuda"
        (self.home / "bin").mkdir(parents=True)
        self.nvcc = self.home / "bin" / "nvcc.exe"
        self.nvcc.write_text("")
        self.nvcc.chmod(0o755)
        self.tc = {"cuda_home": str(self.home), "pytorch_nvcc": None,
                   "cl": "C:/vs/cl.exe", "ninja": "C:/tools/ninja.exe", "torch_cuda": "12.8"}

    def runner(self, version="Cuda compilation tools, release 12.8, V12.8.93", codes="sm_75\nsm_80\n"):
        self.calls = []

        def run(args):
            self.calls.append(list(args))
            return version if args[-1] == "--version" else codes
        return run

    def test_accepts_matching_toolchain_and_records_it(self):
        info = sm75.check_toolchain(self.tc, run=self.runner())
        self.assertEqual(info["nvcc_path"], str(self.nvcc))
        self.assertEqual(info["selected_by"], "CUDA_HOME")
        self.assertEqual(info["cuda_home"], str(self.home))
        self.assertIn("release 12.8", info["nvcc_version"])
        self.assertTrue(info["sm_75"])
        self.assertEqual((info["cl"], info["ninja"]), ("C:/vs/cl.exe", "C:/tools/ninja.exe"))
        self.assertEqual(info["warnings"], [])
        self.assertEqual([c[-1] for c in self.calls], ["--version", "--list-gpu-code"])
        self.assertIn("unverified", info["unverified"])

    def test_minor_mismatch_is_a_warning_not_a_failure(self):
        info = sm75.check_toolchain(self.tc, run=self.runner(version="release 12.6, V12.6.20"))
        self.assertEqual(info["warnings"], ["nvcc CUDA 12.6 differs from torch.version.cuda 12.8 (minor only); "
                                            "no matching policy is established for this protocol."])

    def test_exact_failures(self):
        cases = [
            ({"cuda_home": None}, None, "torch.utils.cpp_extension.CUDA_HOME is unset; nvcc cannot be selected."),
            ({"cl": None}, None, "cl.exe was not found on PATH; start from an x64 Native Tools prompt."),
            ({"ninja": None}, None, "ninja was not found on PATH."),
            ({}, {"version": "release 11.8, V11.8.89"},
             "Selected nvcc CUDA 11 does not match torch.version.cuda 12.8 (major mismatch)."),
            ({}, {"codes": "sm_80\nsm_89\n"}, "Selected nvcc cannot target sm_75."),
            ({}, {"version": "garbage"}, "Could not read the CUDA release from nvcc --version."),
        ]
        for override, runner_args, message in cases:
            with self.subTest(message=message):
                tc = {**self.tc, **override}
                with self.assertRaises(sm75.GuardError) as caught:
                    sm75.check_toolchain(tc, run=self.runner(**(runner_args or {})))
                self.assertEqual(str(caught.exception), message)

    def test_missing_nvcc_executable(self):
        self.nvcc.unlink()
        with self.assertRaisesRegex(sm75.GuardError, r"Selected nvcc is missing or not executable: .*nvcc"):
            sm75.check_toolchain(self.tc, run=self.runner())

    def test_pytorch_nvcc_plain_path_and_wrapper(self):
        other = Path(self.folder.name) / "other-nvcc.exe"
        other.write_text("")
        other.chmod(0o755)
        info = sm75.check_toolchain({**self.tc, "pytorch_nvcc": str(other)}, run=self.runner())
        self.assertEqual((info["nvcc_path"], info["selected_by"]), (str(other), "PYTORCH_NVCC"))
        with self.assertRaisesRegex(sm75.GuardError, "PYTORCH_NVCC must be a plain executable path; "
                                                     "wrappers or commands with arguments are unsupported: ccache nvcc"):
            sm75.check_toolchain({**self.tc, "pytorch_nvcc": "ccache nvcc"}, run=self.runner())

    def test_subprocess_failure_is_a_guard_error(self):
        def run(args):
            raise OSError("boom")
        with self.assertRaisesRegex(sm75.GuardError, "Running .*nvcc.* failed: boom"):
            sm75.check_toolchain(self.tc, run=run)

    def test_inventory_still_does_not_import_torch(self):
        self.assertNotIn("check_toolchain", json.dumps(sm75.inventory()))


# ---- execution boundary: stdlib fixtures only; nothing below is a measurement ----------------

def synthetic_parity():
    return [{"case": c, "method": m, "mode": mode, "slots_checked": sm75.SLOTS, "slots_identical": True,
             "residual_exact": True, "finite": True, "max_abs_error": 0.001, "max_tolerance_fraction": 0.4}
            for c in range(len(sm75.shapes())) for m in sm75.METHODS for mode in sm75.MODES]


def synthetic_inputs():
    return [{**entry, "sha256": dict.fromkeys(("x", "r", "w"), "a" * 64)} for entry in sm75.seed_cases()]


def synthetic_report():
    records = [dict(r, sequence=i) for i, r in enumerate(fixture_records())]
    parity = synthetic_parity()
    probes = [{**row, "max_abs_error": 0.0, "max_tolerance_fraction": 0.0}
              for row in parity if row["mode"] == "graph"]
    return sm75.build_report(hardware={"facts": GOOD}, parity=parity, probes=probes, records=records,
                             inputs=synthetic_inputs(), invocation={"cwd": "fixture", "argv": ["fixture"]},
                             origin="synthetic-fixture")


class FakeCase:
    """Stand-in for a CUDA case; records calls so orchestration order can be asserted."""
    log = []

    def __init__(self, index, fail=None):
        self.index, self.fail = index, fail

    def verify(self, method, mode):
        FakeCase.log.append(("verify", self.index, method, mode))
        if self.fail == (method, mode):
            raise sm75.ParityError(f"fixture parity failure {method} {mode}")
        return {"case": self.index, "method": method, "mode": mode, "slots_checked": sm75.SLOTS,
                "slots_identical": True, "residual_exact": True, "finite": True,
                "max_abs_error": 0.0, "max_tolerance_fraction": 0.0}

    def capture(self):
        FakeCase.log.append(("capture", self.index))

    def verify_probe(self, method):
        FakeCase.log.append(("probe", self.index, method))
        return {**self.verify(method, "graph"), "max_abs_error": 0.0, "max_tolerance_fraction": 0.0}

    def warmup(self, method, mode):
        FakeCase.log.append(("warmup", self.index, method, mode))

    def sample(self, method, mode):
        FakeCase.log.append(("sample", self.index, method, mode))
        return 1.0 + len(FakeCase.log) * 1e-3


class ClockObservationTest(unittest.TestCase):
    def test_records_clock_snapshot_and_unavailable_values(self):
        with patch.object(sm75, "_run", return_value="1710, 1710, N/A, 42, P2") as run:
            observation = sm75.clock_observation()
        self.assertEqual(run.call_args.args[0][0], "nvidia-smi")
        self.assertTrue(observation["utc"].endswith("+00:00"))
        self.assertEqual(observation["clocks.current.sm"], "1710")
        self.assertIsNone(observation["clocks.current.memory"])
        self.assertEqual(observation["temperature.gpu"], "42")
        self.assertEqual(observation["pstate"], "P2")
        with patch.object(sm75, "_run", side_effect=FileNotFoundError):
            unavailable = sm75.clock_observation()
        self.assertTrue(all(value is None for key, value in unavailable.items() if key != "utc"))


class ReplayProbeTest(unittest.TestCase):
    def test_capture_warms_on_side_stream_and_waits_before_replay(self):
        events = []
        caller, side = Mock(), Mock()
        side.wait_stream.side_effect = lambda stream: events.append(("side waits", stream))
        caller.wait_stream.side_effect = lambda stream: events.append(("caller waits", stream))

        @contextmanager
        def stream_context(stream):
            self.assertIs(stream, side)
            events.append("side context")
            yield

        @contextmanager
        def capture_context(graph, *, stream):
            self.assertIs(stream, side)
            events.append("capture")
            yield

        state = sm75.TorchCase.__new__(sm75.TorchCase)
        cuda = SimpleNamespace(current_stream=lambda: caller, Stream=lambda: side, stream=stream_context,
                               CUDAGraph=object, graph=capture_context, synchronize=Mock())
        state.torch = SimpleNamespace(cuda=cuda)
        state.fns = dict(zip(sm75.METHODS, range(3)))
        state.graphs = {}
        state._copy_inputs = lambda: events.append("reset")
        state._ring = lambda arm: events.append(arm)
        with patch.object(sm75, "WARMUPS", 1):
            state.capture()
        self.assertEqual(events, [
            ("side waits", caller), "side context", "reset", 0, "reset", 1, "reset", 2,
            ("caller waits", side), "side context", "reset", "capture", 0, "reset", "capture", 1,
            "reset", "capture", 2, ("caller waits", side),
        ])
        cuda.synchronize.assert_not_called()
        self.assertEqual(set(state.graphs), set(sm75.METHODS))

    def test_changed_input_probe_refuses_noop_and_stale_replays(self):
        class Buffer:
            def __init__(self, value):
                self.value = value

            def fill_(self, value):
                self.value = value

            def copy_(self, src):
                self.value = src.value

            def __getitem__(self, slot):
                return self

            def __eq__(self, other):
                return self

            def all(self):
                return self

            def item(self):
                return True

            def cpu(self):
                return self

            def tolist(self):
                return [[self.value, self.value]]

        for replay, expected_error in (("noop", "residual mismatch"), ("stale", "residual mismatch"),
                                       ("stale-weight", "output error"), ("correct", None)):
            with self.subTest(replay=replay):
                state = sm75.TorchCase.__new__(sm75.TorchCase)
                state.index = 0
                state.inputs = synthetic_inputs()[0]
                state.probe_ref = {"residual": [[1.0, 1.0]], "unrounded": [[2.0, 2.0]]}
                state.xw, state.rw, state.w, state.w_src = map(Buffer, (0.5, 0.25, 1.25, 1.25))
                state.torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=Mock()))
                state.verify = FakeCase(0).verify
                state.capture = Mock()
                state.warmup, state.sample = Mock(), Mock(return_value=1.0)

                def reset():
                    state.xw.fill_(0.5)
                    state.rw.fill_(0.25)

                def replay_graph():
                    if replay == "stale":
                        state.rw.fill_(0.75)
                        state.xw.fill_(1.25)
                    elif replay != "noop":
                        state.rw.fill_(1.0)
                        state.xw.fill_(1.25 if replay == "stale-weight" else state.w.value)

                state._reset = reset
                state.graphs = {method: SimpleNamespace(replay=replay_graph) for method in sm75.METHODS}
                if expected_error:
                    fake_torch = SimpleNamespace(inference_mode=nullcontext)
                    other_cases = [FakeCase(i) for i in (1, 2, 3)]
                    for other, inputs in zip(other_cases, synthetic_inputs()[1:]):
                        other.inputs = inputs
                    with (
                        tempfile.TemporaryDirectory() as directory,
                        patch.dict(sys.modules, {"torch": fake_torch}),
                        patch.object(sm75, "live_facts", return_value=GOOD),
                        patch.object(sm75, "live_toolchain"),
                        patch.object(sm75, "check_toolchain"),
                        patch.object(sm75, "load_extension"),
                        patch.object(sm75, "TorchCase", side_effect=[state] + other_cases),
                        patch.object(sm75, "clock_observation"),
                        patch.object(sm75, "write_report_exclusive") as write,
                    ):
                        output = Path(directory) / "out.json"
                        with self.assertRaisesRegex(sm75.ParityError, expected_error):
                            sm75.run_live(output)
                        self.assertFalse(output.exists())
                        write.assert_not_called()
                    state.warmup.assert_not_called()
                    state.sample.assert_not_called()
                else:
                    result = state.verify_probe(sm75.METHODS[0])
                    self.assertEqual(result["slots_checked"], sm75.SLOTS)
                    self.assertEqual(result["max_abs_error"], 0.0)
                self.assertEqual((state.xw.value, state.rw.value, state.w.value), (0.5, 0.25, 1.25))


class SeedManifestTest(unittest.TestCase):
    def test_seed_manifest_and_canonical_bytes(self):
        manifest = sm75.plan()["seed_manifest"]
        self.assertEqual(manifest["scope"]["fresh_holdout_dtype"], "float16")
        self.assertIn([7, 4097], manifest["scope"]["known_fp32_pairs"])
        self.assertEqual([case["torch_cpu_seed"] for case in manifest["cases"]], list(range(207507, 207511)))
        self.assertEqual(sm75.fp16_digest([1.0, -0.0, 2.0]),
                         hashlib.sha256(bytes.fromhex("003c00800040")).hexdigest())

    def test_receipt_verifies_seed_manifest_and_probe_coverage(self):
        base = synthetic_report()
        result = sm75.verify_report(base)
        self.assertEqual((result["parity_records"], result["graph_probe_records"]), (24, 12))
        for mutate in (lambda r: r["graph_probe"].pop(),
                       lambda r: r["inputs"][0].__setitem__("torch_cpu_seed", 1),
                       lambda r: r["inputs"][0]["sha256"].__setitem__("x", "bad"),
                       lambda r: r["plan"]["seed_manifest"]["cases"].pop()):
            report = json.loads(json.dumps(base))
            mutate(report)
            report["receipt_sha256"] = sm75.seal(report)
            with self.assertRaises(ValueError):
                sm75.verify_report(report)


    def test_legacy_receipt_verifies_without_claiming_probe_coverage(self):
        report = synthetic_report()
        report["schema"] = "rmsnorm-sm75-fp16-run-v1"
        for key in ("graph_probe", "inputs", "invocation"):
            del report[key]
        for key in ("graph_probe", "seed_manifest"):
            del report["plan"][key]
        report["receipt_sha256"] = sm75.seal(report)
        result = sm75.verify_report(report)
        self.assertEqual(result["graph_probe_records"], 0)
        self.assertEqual(result["parity_records"], 24)


class ParityCheckTest(unittest.TestCase):
    def setUp(self):
        self.x, self.r, self.w = [[0.5, 1.0, 2.0]], [[2.0 ** -10] * 3], [0.3, 1.1, 1.7]
        self.ref = sm75.reference_matrix(self.x, self.r, self.w, 1e-5)

    def record(self, out_r, out_x, identical=True):
        return sm75.check_parity(out_r, out_x, self.ref, case=0, method="m", mode="eager", slots=16,
                                 slots_identical=identical)

    def test_exact_values_pass(self):
        rec = self.record([[0.5009765625, 1.0009765625, 2.0]], [[0.11358642578125, 0.83203125, 2.5703125]])
        self.assertTrue(rec["residual_exact"] and rec["finite"] and rec["slots_identical"])
        self.assertLessEqual(rec["max_tolerance_fraction"], 1.0)
        self.assertEqual(rec["slots_checked"], 16)

    def test_each_violation_raises(self):
        good_r, good_x = [[0.5009765625, 1.0009765625, 2.0]], [[0.11358642578125, 0.83203125, 2.5703125]]
        cases = {"residual": ([[0.5009765625, 1.0009765625, 2.0009765625]], good_x),
                 "output": (good_r, [[0.12, 0.83203125, 2.5703125]]),
                 "nan": (good_r, [[float("nan"), 0.83203125, 2.5703125]]),
                 "inf": (good_r, [[float("inf"), 0.83203125, 2.5703125]]),
                 "shape": (good_r, [[0.1, 0.8]])}
        for name, (out_r, out_x) in cases.items():
            with self.subTest(name):
                with self.assertRaises(sm75.ParityError):
                    self.record(out_r, out_x)
        with self.assertRaisesRegex(sm75.ParityError, "slots differ"):
            self.record(good_r, good_x, identical=False)


class ProtocolOrchestrationTest(unittest.TestCase):
    def setUp(self):
        FakeCase.log = []

    def test_all_parity_precedes_any_timing_and_matrix_is_complete(self):
        states = [FakeCase(i) for i in range(len(sm75.shapes()))]
        parity, probes, records = sm75.run_protocol(states)
        kinds = [entry[0] for entry in FakeCase.log]
        self.assertLess(max(i for i, k in enumerate(kinds) if k in ("verify", "probe", "capture")),
                        min(i for i, k in enumerate(kinds) if k in ("warmup", "sample")))
        self.assertEqual(len(parity), len(sm75.shapes()) * 6)
        self.assertEqual(len(probes), 12)
        sm75.validate_records(records)
        self.assertEqual([r["sequence"] for r in records], list(range(len(records))))
        sampled = [(e[1], e[3], e[2]) for e in FakeCase.log if e[0] == "sample"]
        self.assertEqual(sampled, [(r["case"], r["mode"], r["method"]) for r in records])
        # an eager block for a case finishes before its graph block starts (modes never interleave)
        for case in range(len(states)):
            modes = [r["mode"] for r in records if r["case"] == case]
            self.assertEqual(modes, sorted(modes, key=sm75.MODES.index))

    def test_parity_failure_stops_before_any_warmup_or_sample(self):
        states = [FakeCase(0), FakeCase(1, fail=("custom_fused", "graph"))] + [FakeCase(i) for i in (2, 3)]
        with self.assertRaises(sm75.ParityError):
            sm75.run_protocol(states)
        self.assertFalse([e for e in FakeCase.log if e[0] in ("warmup", "sample")])

    def test_nonfinite_sample_aborts(self):
        class Bad(FakeCase):
            def sample(self, method, mode):
                return float("nan")
        with self.assertRaises(ValueError):
            sm75.run_protocol([Bad(i) for i in range(len(sm75.shapes()))])


class ReceiptTest(unittest.TestCase):
    def test_round_trip_verifies_and_is_labelled_not_hardware(self):
        report = synthetic_report()
        result = sm75.verify_report(json.loads(json.dumps(report)))
        self.assertEqual(result["claimed_origin"], "synthetic-fixture")
        self.assertTrue(result["synthetic"])
        self.assertIs(result["origin_verified"], False)
        self.assertIs(result["hardware_evidence"], False)
        self.assertEqual(result["records"], len(sm75.shapes()) * 2 * 3 * sm75.ROUNDS)
        self.assertEqual(report["summary"][0]["samples"], sm75.ROUNDS)
        for key in ("p50_us", "p90_us", "p95_us"):
            self.assertIn(key, report["summary"][0])

    def test_pairs_align_by_round_and_are_recomputable(self):
        report = synthetic_report()
        by = {}
        for r in report["records"]:
            by.setdefault((r["case"], r["mode"], r["round"]), {})[r["method"]] = r["us_per_call"]
        for row in report["paired"]:
            ratios = sorted(by[(row["case"], row["mode"], rd)][row["numerator"]] /
                            by[(row["case"], row["mode"], rd)][row["denominator"]] for rd in range(sm75.ROUNDS))
            self.assertAlmostEqual(row["median_numerator_over_denominator"],
                                   (ratios[sm75.ROUNDS // 2 - 1] + ratios[sm75.ROUNDS // 2]) / 2)
            self.assertEqual(row["rounds"], sm75.ROUNDS)

    def test_tampering_is_detected(self):
        base = json.loads(json.dumps(synthetic_report()))

        def mutate(fn):
            report = json.loads(json.dumps(base))
            fn(report)
            return report

        def retimed(report):
            report["records"][0]["us_per_call"] += 1.0

        def resealed(report):
            report["records"][0]["us_per_call"] += 1.0
            report["receipt_sha256"] = sm75.seal(report)

        def parity_fail(report):
            report["parity"][0]["residual_exact"] = False
            report["receipt_sha256"] = sm75.seal(report)

        def missing_parity(report):
            report["parity"].pop()
            report["receipt_sha256"] = sm75.seal(report)

        def dup(report):
            report["records"].append(dict(report["records"][0]))
            report["receipt_sha256"] = sm75.seal(report)

        def status(report):
            report["status"] = "partial"
            report["receipt_sha256"] = sm75.seal(report)

        def bad_device(report):
            report["hardware"]["facts"]["name"] = "NVIDIA L4"
            report["receipt_sha256"] = sm75.seal(report)

        for name, fn in {"retimed": retimed, "resealed": resealed, "parity_fail": parity_fail,
                         "missing_parity": missing_parity, "duplicate": dup, "status": status,
                         "device": bad_device}.items():
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    sm75.verify_report(mutate(fn))

    def test_exclusive_write_refuses_overwrite_and_leaves_no_partial(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "run.json"
            sm75.write_report_exclusive(target, synthetic_report())
            self.assertEqual(sm75.verify_report(json.loads(target.read_text()))["claimed_origin"], "synthetic-fixture")
            with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
                sm75.write_report_exclusive(target, synthetic_report())
            bad = synthetic_report()
            bad["summary"][0]["p50_us"] = float("nan")
            other = Path(d) / "other.json"
            with self.assertRaises(ValueError):
                sm75.write_report_exclusive(other, bad)
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ["run.json"])

    def test_cli_verify_report(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "r.json"
            sm75.write_report_exclusive(path, synthetic_report())
            ok = cli("--verify-report", str(path))
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertFalse(json.loads(ok.stdout)["hardware_evidence"])
            data = json.loads(path.read_text())
            data["records"][0]["us_per_call"] += 1
            path.write_text(json.dumps(data))
            bad = cli("--verify-report", str(path))
            self.assertEqual(bad.returncode, 2)
            self.assertEqual(bad.stderr, "error: receipt checksum mismatch\n")
            path.write_text("[")
            self.assertEqual(cli("--verify-report", str(path)).returncode, 2)


class ReceiptHardeningTest(unittest.TestCase):
    def reseal(self, fn):
        report = json.loads(json.dumps(synthetic_report()))
        fn(report)
        report["receipt_sha256"] = sm75.seal(report)
        return report

    def test_precreated_foreign_partial_is_not_deleted_or_used(self):
        with tempfile.TemporaryDirectory() as d:
            foreign = Path(d) / "new.json.partial"
            foreign.write_text("someone else's data")
            sm75.write_report_exclusive(Path(d) / "new.json", synthetic_report())
            self.assertEqual(foreign.read_text(), "someone else's data")
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ["new.json", "new.json.partial"])
            sm75.verify_report(json.loads((Path(d) / "new.json").read_text()))

    def test_overwrite_refusal_keeps_existing_and_foreign_files(self):
        with tempfile.TemporaryDirectory() as d:
            target, foreign = Path(d) / "new.json", Path(d) / "new.json.partial"
            target.write_text("existing")
            foreign.write_text("other writer")
            with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
                sm75.write_report_exclusive(target, synthetic_report())
            self.assertEqual((target.read_text(), foreign.read_text()), ("existing", "other writer"))
            self.assertEqual(len(list(Path(d).iterdir())), 2)

    def test_race_losing_publish_leaves_no_temp_of_ours(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "new.json"
            real_link = sm75.os.link

            def losing_link(src, dst):
                Path(dst).write_text("winner")
                return real_link(src, dst)

            sm75.os.link = losing_link
            try:
                with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
                    sm75.write_report_exclusive(target, synthetic_report())
            finally:
                sm75.os.link = real_link
            self.assertEqual([p.name for p in Path(d).iterdir()], ["new.json"])
            self.assertEqual(target.read_text(), "winner")

    def test_origin_is_claimed_never_verified(self):
        report = self.reseal(lambda r: r.__setitem__("origin", "live-run"))
        result = sm75.verify_report(report)
        self.assertEqual(result["claimed_origin"], "live-run")
        self.assertIs(result["origin_verified"], False)
        self.assertIs(result["hardware_evidence"], False)
        self.assertFalse(result["synthetic"])
        self.assertIn("does not authenticate", result["note"])

    def test_unknown_origin_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown receipt origin"):
            sm75.verify_report(self.reseal(lambda r: r.__setitem__("origin", "measured-on-rtx")))

    def test_plan_and_protocol_are_enforced_without_pinning_code_hashes(self):
        for name, fn in {
            "protocol": lambda r: r.__setitem__("protocol", "other"),
            "plan protocol": lambda r: r["plan"].__setitem__("protocol", "other"),
            "plan matrix": lambda r: r["plan"]["matrix"].pop(),
            "plan rounds": lambda r: r["plan"]["timing"].__setitem__("rounds", 3),
            "plan epsilon": lambda r: r["plan"].__setitem__("epsilon", 1e-6),
            "plan device": lambda r: r["plan"]["required_device"].__setitem__("name", "NVIDIA L4"),
            "plan methods": lambda r: r["plan"].__setitem__("methods", ["torch_native"]),
        }.items():
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    sm75.verify_report(self.reseal(fn))

        for schema in (sm75.LEGACY_SCHEMA, sm75.SCHEMA):
            with self.subTest(schema=schema):
                report = json.loads(json.dumps(synthetic_report()))
                report["schema"] = schema
                report["origin"] = "live-run"
                report["sources"] = report["plan"]["source_sha256"] = {
                    "compare_sm75.py": "0" * 64, "kernel.cu": "1" * 64,
                }
                report["receipt_sha256"] = sm75.seal(report)
                result = sm75.verify_report(report)
                self.assertFalse(result["sources_match_current_checkout"])
                self.assertFalse(result["origin_verified"])
                self.assertFalse(result["hardware_evidence"])

    def test_frozen_plan_coordinates_require_exact_types_in_both_schemas(self):
        for schema in (sm75.LEGACY_SCHEMA, sm75.SCHEMA):
            for field, path, alias in (
                ("rows", ("matrix", 0), True),
                ("width", ("matrix", 0), 4096.0),
                ("device_count", ("required_device",), True),
                (0, ("required_device", "capability"), 7.0),
                ("seed", ("timing",), float(sm75.SEED)),
                ("rounds", ("timing",), float(sm75.ROUNDS)),
                ("calls_per_sample", ("timing",), float(sm75.SLOTS)),
                ("warmups_per_method_mode", ("timing",), float(sm75.WARMUPS)),
            ):
                with self.subTest(schema=schema, path=path, field=field):
                    report = json.loads(json.dumps(synthetic_report()))
                    report["schema"] = schema
                    section = report["plan"]
                    for key in path:
                        section = section[key]
                    section[field] = alias
                    report["receipt_sha256"] = sm75.seal(report)
                    with self.assertRaisesRegex(ValueError, "receipt plan"):
                        sm75.verify_report(report)

    def test_frozen_seed_manifest_and_input_coordinates_require_exact_types(self):
        for field, alias in (("case", False), ("rows", True), ("width", 4096.0),
                             ("torch_cpu_seed", float(sm75.SEED))):
            with self.subTest(section="seed manifest", field=field):
                report = self.reseal(lambda r: r["plan"]["seed_manifest"]["cases"][0].__setitem__(field, alias))
                with self.assertRaisesRegex(ValueError, "receipt seed manifest"):
                    sm75.verify_report(report)
            with self.subTest(section="inputs", field=field):
                report = self.reseal(lambda r: r["inputs"][0].__setitem__(field, alias))
                with self.assertRaisesRegex(ValueError, "receipt input cases"):
                    sm75.verify_report(report)
        report = self.reseal(lambda r: r["plan"]["graph_probe"].__setitem__("r", False))
        with self.assertRaisesRegex(ValueError, "graph probe differs"):
            sm75.verify_report(report)

    def test_report_capability_requires_integer_coordinates(self):
        def set_capability(report):
            report["hardware"]["facts"]["capability"][0] = 7.0

        with self.assertRaisesRegex(sm75.GuardError, "Expected compute capability 7.5"):
            sm75.verify_report(self.reseal(set_capability))

    def test_recomputed_results_reject_coordinate_and_numeric_aliases(self):
        base = synthetic_report()
        for record in base["records"]:
            record["us_per_call"] = 1.0
        base["summary"] = sm75.summarize(base["records"])
        base["paired"] = sm75.paired_ratios(base["records"])
        messages = {"summary": "summary does not match", "paired": "paired ratios do not match"}
        for section, field, alias in (
            ("summary", "case", False), ("summary", "samples", float(sm75.ROUNDS)),
            ("summary", "p50_us", True),
            ("paired", "case", False), ("paired", "rounds", float(sm75.ROUNDS)),
            ("paired", "rounds_denominator_faster", 0.0),
            ("paired", "median_numerator_over_denominator", True),
        ):
            with self.subTest(section=section, field=field):
                report = json.loads(json.dumps(base))
                report[section][0][field] = alias
                report["receipt_sha256"] = sm75.seal(report)
                with self.assertRaisesRegex(ValueError, messages[section]):
                    sm75.verify_report(report)

    def test_recomputed_latency_and_ratio_accept_equivalent_integer_and_float_values(self):
        for schema in (sm75.LEGACY_SCHEMA, sm75.SCHEMA):
            with self.subTest(schema=schema):
                report = json.loads(json.dumps(synthetic_report()))
                report["schema"] = schema
                for record in report["records"]:
                    record["us_per_call"] = 1
                report["summary"] = sm75.summarize(report["records"])
                report["paired"] = sm75.paired_ratios(report["records"])
                report["summary"][0].update(median_us=1, p50_us=1.0, p90_us=1.0, p95_us=1.0)
                report["paired"][0]["median_numerator_over_denominator"] = 1
                report["receipt_sha256"] = sm75.seal(report)
                self.assertEqual(sm75.verify_report(report)["records"], len(report["records"]))

    def test_cli_rejects_duplicate_keys_and_deeply_nested_json(self):
        receipt = json.dumps(synthetic_report())
        duplicate = receipt.replace('"case": 0', '"case": 99, "case": 0', 1)
        self.assertNotEqual(duplicate, receipt)
        self.assertEqual(json.loads(duplicate), json.loads(receipt))
        nested = "[" * 2000 + "0" + "]" * 2000
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "r.json"
            for name, payload in (("duplicate object key", duplicate), ("excessive nesting", nested)):
                with self.subTest(name=name):
                    path.write_text(payload, encoding="utf-8")
                    result = cli("--verify-report", str(path), block_torch=True)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertEqual(result.stdout, "")
                    self.assertTrue(result.stderr.startswith("error: "), result.stderr)
                    self.assertNotIn("Traceback", result.stderr)
                    if name == "duplicate object key":
                        self.assertIn("duplicate receipt JSON key", result.stderr)

    def test_parity_values_must_be_finite_and_nonnegative(self):
        for key, value in (("max_abs_error", -0.1), ("max_abs_error", float("inf")),
                           ("max_tolerance_fraction", -0.5), ("max_tolerance_fraction", 1.5)):
            with self.subTest(key=key, value=value):
                with self.assertRaises(ValueError):
                    sm75.verify_report(self.reseal(lambda r: r["parity"][0].__setitem__(key, value)))

    def test_summary_has_conventional_median_beside_nearest_rank_p50(self):
        records = [{"case": 0, "mode": "eager", "method": "custom_fused", "us_per_call": v}
                   for v in (1.0, 2.0, 3.0, 10.0)]
        row = sm75.summarize(records)[0]
        self.assertEqual((row["samples"], row["median_us"], row["p50_us"]), (4, 2.5, 2.0))
        self.assertEqual((row["p90_us"], row["p95_us"]), (10.0, 10.0))
        report = synthetic_report()
        self.assertEqual(report["summary"][0]["median_us"], sm75.statistics.median(
            [r["us_per_call"] for r in report["records"] if (r["case"], r["mode"], r["method"]) ==
             (report["summary"][0]["case"], report["summary"][0]["mode"], report["summary"][0]["method"])]))
        tampered = self.reseal(lambda r: r["summary"][0].__setitem__("median_us", 99.0))
        with self.assertRaisesRegex(ValueError, "summary does not match"):
            sm75.verify_report(tampered)

    def test_warmup_scope_is_stated_precisely(self):
        scope = sm75.plan()["timing"]["warmup_scope"]
        self.assertIn("before parity", scope)
        self.assertIn("after all parity", scope)
        self.assertNotIn("all warmups", scope.replace("not all warmups", ""))


class RunGateOrderTest(unittest.TestCase):
    """run_live must clear the device and toolchain gates before building anything."""

    def test_wrong_device_stops_before_extension_build(self):
        calls = []
        orig = (sm75.live_facts, sm75.load_extension)
        sm75.live_facts = lambda: {**GOOD, "name": "NVIDIA L4"}
        sm75.load_extension = lambda *a, **k: calls.append("build")
        try:
            with tempfile.TemporaryDirectory() as d:
                with self.assertRaises(sm75.GuardError):
                    sm75.run_live(Path(d) / "out.json")
                self.assertEqual(calls, [])
                self.assertEqual(list(Path(d).iterdir()), [])
        finally:
            sm75.live_facts, sm75.load_extension = orig

    def test_toolchain_failure_stops_before_extension_build(self):
        calls = []
        orig = (sm75.live_facts, sm75.live_toolchain, sm75.load_extension)
        sm75.live_facts = lambda: dict(GOOD)
        sm75.live_toolchain = lambda cuda: {"cuda_home": None, "pytorch_nvcc": None, "torch_cuda": cuda,
                                            "cl": None, "ninja": None}
        sm75.load_extension = lambda *a, **k: calls.append("build")
        try:
            with tempfile.TemporaryDirectory() as d:
                with self.assertRaisesRegex(sm75.GuardError, "CUDA_HOME is unset"):
                    sm75.run_live(Path(d) / "out.json")
                self.assertEqual(calls, [])
        finally:
            sm75.live_facts, sm75.live_toolchain, sm75.load_extension = orig

    def test_run_source_has_no_cpu_or_alternate_baseline_fallback(self):
        text = SCRIPT.read_text()
        self.assertIn("r.add_(x)", text)
        self.assertIn("torch.nn.functional.rms_norm", text)
        from inspect import getsource
        self.assertNotIn("cpu", getsource(sm75.native_baseline))
        self.assertNotIn("torch_composed", text)


class SourceContractTest(unittest.TestCase):
    def test_sm75_only_and_stdlib_only_module(self):
        text = SCRIPT.read_text()
        self.assertIn("compute_75,code=sm_75", text)
        self.assertNotIn("sm_89", text)
        self.assertNotIn("vllm", text.lower())
        top_level_imports = [line for line in text.splitlines() if line.startswith(("import ", "from "))]
        self.assertFalse([line for line in top_level_imports if "torch" in line])


if __name__ == "__main__":
    unittest.main()


class ReceiptBoundaryRegressionTest(unittest.TestCase):
    def test_timing_and_coordinate_types_are_exact(self):
        records = fixture_records()
        for key, value in (("us_per_call", True), ("case", False), ("round", 0.0), ("order", False)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                sm75.validate_records([dict(records[0], **{key: value}), *records[1:]])

    def test_resealed_null_plan_exits_cleanly(self):
        report = synthetic_report()
        report["plan"] = None
        report["receipt_sha256"] = sm75.seal(report)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            result = cli("--verify-report", str(path))
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertNotIn("Traceback", result.stderr)

    def test_resealed_boolean_parity_metrics_are_rejected(self):
        report = synthetic_report()
        report["parity"][0]["max_abs_error"] = False
        report["receipt_sha256"] = sm75.seal(report)
        with self.assertRaises(ValueError):
            sm75.verify_report(report)

    def test_resealed_provenance_cannot_misstate_contract_sources_or_sequence(self):
        for field in ("contract", "sources", "sequence"):
            with self.subTest(field=field):
                report = synthetic_report()
                if field == "contract":
                    report["plan"]["contract"]["residual"] = "unrounded FP32"
                elif field == "sources":
                    report["sources"] = report["plan"]["source_sha256"] = {}
                else:
                    report["records"][0]["sequence"] = -5
                report["receipt_sha256"] = sm75.seal(report)
                with self.assertRaisesRegex(ValueError, field):
                    sm75.verify_report(report)
