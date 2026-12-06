import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
try:
    import colab_l4_preflight as wrapper
finally:
    sys.path.pop(0)


class L4PreflightTest(unittest.TestCase):
    def test_real_failing_child_keeps_exit_and_reports_only_safe_facts(self):
        with tempfile.TemporaryDirectory() as temp:
            child = Path(temp) / "compare_colab_native.py"
            child.write_text(
                "import sys\n"
                "assert sys.argv[1:] == ['--check-runtime']\n"
                "print('private session data')\n"
                "print('STOP: ValueError: required executable missing: /private/nvcc', file=sys.stderr)\n"
                "sys.exit(2)\n"
            )
            inventory = {"gpu": [{"name": "NVIDIA L4", "capability": "8.9"}],
                         "dependencies": {"ninja_on_path": True, "nvcc_on_path": False}}
            with patch.object(wrapper, "runtime_inventory", return_value=inventory):
                exit_code, report = wrapper.preflight(child)
            self.assertEqual(exit_code, 2)
            self.assertEqual(report["reason"], "nvcc_missing")
            self.assertEqual(report["runtime"], inventory)
            self.assertEqual(report["child_exit"], 2)
            self.assertNotIn("private", json.dumps(report))

    def test_unrecognized_error_is_not_forwarded(self):
        with patch.object(wrapper, "runtime_inventory", return_value={}), patch.object(
            wrapper, "capture", return_value=subprocess.CompletedProcess(
                [], 2, "unexpected private stdout", "STOP: RuntimeError: private stderr")
        ):
            code, report = wrapper.preflight(Path("fixture"))
        self.assertEqual(code, 2)
        self.assertEqual(report["reason"], "unclassified_preflight_failure")
        self.assertNotIn("private", json.dumps(report))

    def test_unapproved_bundle_is_rejected_before_launch(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bundle.zip"
            path.write_bytes(b"fixture")
            with patch.object(wrapper, "preflight") as preflight:
                code, report = wrapper.check_bundle(path)
            preflight.assert_not_called()
            self.assertEqual((code, report["reason"]), (2, "bundle_checksum_mismatch"))

    def test_probe_reports_smi_identity_with_torch_import_blocked(self):
        with patch.dict(sys.modules, {"torch": None}), patch.object(
            wrapper, "stdout", return_value="NVIDIA L4, 8.9, 550.54.14\n"
        ) as query:
            inventory = wrapper.probe()
        self.assertEqual(inventory["gpu"], [
            {"name": "NVIDIA L4", "capability": "8.9", "driver_version": "550.54.14"}
        ])
        self.assertFalse(inventory["dependencies"]["torch_importable"])
        self.assertEqual(query.call_args.args[0][0], "nvidia-smi")
