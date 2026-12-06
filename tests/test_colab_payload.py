"""Check generated task guardrails locally, without running Colab or a GPU."""
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ColabPayloadTest(unittest.TestCase):
    def test_generation_and_device_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            for gpu, name, cap in (("T4", "Tesla T4", "7.5"), ("L4", "NVIDIA L4", "8.9"),
                                   ("A100", "NVIDIA A100-SXM4-40GB", "8.0"),
                                   ("H100", "NVIDIA H100 80GB HBM3", "9.0")):
                with self.subTest(gpu=gpu):
                    payload = Path(directory) / f"{gpu}.py"
                    subprocess.run([sys.executable, "-B", str(ROOT/"showcase/prepare_colab.py"),
                                    str(payload), "--gpu", gpu], check=True, capture_output=True)
                    module = runpy.run_path(str(payload))
                    check = module["checked_device"]
                    self.assertEqual(check(f"{name}, 581.95, {cap}\n")["capability"], cap)
                    for wrong in (f"{name}, 581.95, 5.0", f"Other, 581.95, {cap}",
                                  f"{name}, 581.95, {cap}\n{name}, 581.95, {cap}"):
                        with self.assertRaises(SystemExit):
                            check(wrong)
                    parity = module["check_parity"]
                    metadata = f"device={name}\nsm={cap.replace('.', '')}\nparity=passed\n"
                    parity(metadata, {"name": name}, cap.replace(".", ""))
                    with self.assertRaises(SystemExit):
                        parity(metadata.replace("passed", "failed"), {"name": name}, cap.replace(".", ""))
