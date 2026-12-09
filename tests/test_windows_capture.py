import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from windows.summarize import read_capture, summarize

CAP = Path(__file__).resolve().parents[1] / "evidence/rtx2070-win-fp16-2026-12-03"


class WindowsCapture(unittest.TestCase):
    def test_cli_rejects_missing_capture_without_local_paths(self):
        with TemporaryDirectory() as folder:
            result = subprocess.run(
                [sys.executable, "-m", "windows.summarize", folder], capture_output=True, text=True,
            )
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr, "error: could not read a complete Windows FP16 capture\n")

    def test_summary_reproducible(self):
        saved = json.loads((CAP / "summary.json").read_text())
        self.assertEqual(summarize(CAP), saved)
        self.assertEqual(saved["timings"], 1728)
        self.assertLess(saved["ratios"]["graph"]["min_ratio"], 1)

    def test_refuses_missing_and_nonfinite_samples(self):
        lines = (CAP / "timings.csv").read_text().splitlines()
        with TemporaryDirectory() as folder:
            csv = Path(folder) / "instrument.csv"
            for data in (lines[:-1], [*lines[:-1], lines[-1].rsplit(",", 1)[0] + ",nan"]):
                csv.write_text("\n".join(data) + "\n")
                with self.assertRaises(ValueError):
                    read_capture(csv, CAP / "metadata.txt")

    def test_refuses_oversize_and_nonfinite_summary(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            csv = root / "timings.csv"
            csv.write_bytes(b" " * (256 * 1024 + 1))
            with self.assertRaisesRegex(ValueError, "size limit"):
                read_capture(csv, CAP / "metadata.txt")
            (root / "metadata.txt").write_bytes((CAP / "metadata.txt").read_bytes())
            lines = (CAP / "timings.csv").read_text().splitlines()
            timings = [line.rsplit(",", 1)[0] + (",1e308" if ",split," in line else ",1e-300")
                       for line in lines[1:]]
            csv.write_text("\n".join([lines[0], *timings]) + "\n")
            with self.assertRaisesRegex(ValueError, "ratio out of range"):
                summarize(root)

    def test_refuses_wrong_device(self):
        with TemporaryDirectory() as folder:
            meta = Path(folder) / "metadata.txt"
            meta.write_text((CAP / "metadata.txt").read_text().replace("RTX 2070", "L4"))
            with self.assertRaises(ValueError):
                read_capture(CAP / "timings.csv", meta)
