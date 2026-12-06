import importlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
try:
    native = importlib.import_module("compare_colab_native")
finally:
    sys.path.pop(0)


class ColabNativeTest(unittest.TestCase):
    def test_bundle_is_reproducible_and_rejects_changed_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first, second = root / "one.zip", root / "two.zip"
            native.package("l4", first)
            native.package("l4", second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            with zipfile.ZipFile(first) as archive:
                self.assertEqual(set(archive.namelist()), {*native.SOURCES, "manifest.json"})
                archive.extractall(root)
            with patch.object(native, "ROOT", root), patch.dict(sys.modules, {"torch": None}):
                manifest = native.read_manifest()
                self.assertEqual(manifest["target"], native.TARGETS["l4"])
                plan = native.plan(manifest)
                self.assertEqual(plan["matrix"][-1]["width"], 4097)
                self.assertTrue(plan["native_baseline"]["copy_in_timed_region"])
                (root / "kernel.cu").write_text("changed")
                with self.assertRaisesRegex(ValueError, "fingerprint"):
                    native.read_manifest()

    def test_wrong_device_never_accepted_as_another_target(self):
        facts = {"name": "Tesla T4", "capability": [7, 5], "device_count": 1,
                 "system": "Linux", "torch": "example", "torch_cuda": "12.8",
                 "cuda_available": True, "rms_norm_callable": True}
        native.validate_device(facts, native.TARGETS["t4"])
        with self.assertRaisesRegex(ValueError, "NVIDIA L4"):
            native.validate_device(facts, native.TARGETS["l4"])
        with self.assertRaisesRegex(ValueError, "CUDA-enabled PyTorch"):
            native.validate_device(dict(facts, torch_cuda=None), native.TARGETS["t4"])

    def test_toolkit_rejects_wrong_arch_or_major(self):
        def validate(version, codes):
            return native.validate_nvcc(version, codes, "12.8", "sm_89")
        validate("Cuda compilation tools, release 12.8, V12.8.93", "sm_75\nsm_89")
        with self.assertRaisesRegex(ValueError, "sm_89"):
            validate("release 12.8", "sm_75")
        with self.assertRaisesRegex(ValueError, "major"):
            validate("release 13.0", "sm_89")

    def test_changed_runtime_stops_before_build_import(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules, {"torch": None}):
            output = Path(temp) / "receipt.json"
            manifest = native.manifest_for("l4")
            with patch.object(native, "check_runtime", return_value={"python": "current"}):
                with self.assertRaisesRegex(ValueError, "differs from the approved preflight"):
                    native.run(manifest, {"python": "previous"}, output)
            self.assertEqual(list(Path(temp).iterdir()), [])

    def test_offline_receipt_recomputes_raw_rows_and_requires_changed_input_probe(self):
        core = native.core
        manifest = native.manifest_for("l4")
        facts = {"system": "Linux", "torch_cuda": "12.8", "cuda_available": True,
                 "device_count": 1, "name": "NVIDIA L4", "capability": [8, 9],
                 "rms_norm_callable": True}
        runtime = {"facts": facts, "target": manifest["target"], "sources": manifest["source_sha256"],
                   "nvcc_version": "release 12.8", "nvcc_gpu_codes": ["sm_89"]}
        parity, records = [], []
        for case in range(len(core.shapes())):
            for mode in core.MODES:
                for method in core.METHODS:
                    parity.append({"case": case, "mode": mode, "method": method, "slots_identical": True,
                                   "slots_checked": core.SLOTS, "residual_exact": True, "finite": True,
                                   "max_tolerance_fraction": 0.0, "max_abs_error": 0.0})
                for round_index in range(core.ROUNDS):
                    for pos, method in enumerate(core.order(case, mode, round_index)):
                        latency = {"torch_native": 6.0, "custom_split": 4.0, "custom_fused": 2.0}
                        records.append({"case": case, "mode": mode, "method": method, "round": round_index,
                                        "order": pos, "sequence": len(records), "us_per_call": latency[method]})
        inputs = [{**case, "sha256": dict.fromkeys(("x", "r", "w"), "0" * 64)}
                  for case in core.seed_cases()]
        report = {"schema": native.PROTOCOL, "plan": native.plan(manifest), "status": "completed",
                  "origin": "synthetic-fixture", "runtime": runtime, "extension_binary_sha256": "0" * 64,
                  "records": records, "inputs": inputs, "parity": parity,
                  "graph_probe": [row for row in parity if row["mode"] == "graph"],
                  "summary": core.summarize(records), "paired": core.paired_ratios(records)}
        report["receipt_sha256"] = core.seal(report)
        self.assertEqual(native.verify_report(report, manifest),
                         {"records": 720, "parity_records": 24, "graph_probe_records": 12,
                          "origin_verified": False})
        fused_graph = next(row for row in report["paired"] if row["case"] == 0 and row["mode"] == "graph"
                           and row["numerator"] == "torch_native" and row["denominator"] == "custom_fused")
        self.assertEqual(fused_graph["median_numerator_over_denominator"], 3.0)

        report["records"][0]["us_per_call"] *= 100
        report["receipt_sha256"] = core.seal(report)
        with self.assertRaisesRegex(ValueError, "summary"):
            native.verify_report(report, manifest)
        report["graph_probe"].pop()
        report["receipt_sha256"] = core.seal(report)
        with self.assertRaisesRegex(ValueError, "parity records"):
            native.verify_report(report, manifest)
