import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import app


class WorkflowTest(unittest.TestCase):
    def test_demo_is_deterministic_and_explicitly_simulated(self):
        command = [sys.executable, "app.py", "demo"]
        first = subprocess.check_output(command, text=True)
        self.assertEqual(first, subprocess.check_output(command, text=True))
        self.assertEqual(len(first.splitlines()), 26)
        self.assertTrue(first.startswith("source=simulated\n"))
        self.assertIn("estimated_logical_bytes_per_call", first)
        self.assertIn("1,1,fused,10,1.45,24\n", first)

    def test_external_capture_errors_hide_local_paths_and_bound_reads(self):
        with tempfile.TemporaryDirectory() as directory:
            timing = Path(directory) / "timing.csv"
            meta = Path(directory) / "metadata.txt"
            command = [sys.executable, "app.py", "validate", str(timing), "--metadata", str(meta)]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stderr, "error: unable to read capture input\n")
            timing.write_bytes(b"x" * (256 * 1024 + 1))
            meta.write_text("")
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stderr, "error: timing CSV exceeds the capture size limit\n")

    def test_raw_files_and_rejections(self):
        # Fabricated device metadata and timings for CLI validation only.
        metadata = {
            **app.PROTOCOL,
            "device": "Synthetic Test Device",
            "sm": "75",
            "driver_api": "12000",
            "runtime": "12000",
            "toolkit": "12.0.0",
        }
        raw = app.simulated_csv().getvalue()
        lines = raw.splitlines(keepends=True)
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "timings.csv"
            metadata_path = Path(directory) / "metadata.txt"
            command = [
                sys.executable, "app.py", "validate", str(csv_path),
                "--metadata", str(metadata_path),
            ]
            sidecar = "".join(f"{key}={value}\n" for key, value in metadata.items())
            metadata_path.write_text(sidecar)
            csv_path.write_text(raw, newline="")
            result = subprocess.run(command, text=True, capture_output=True, check=True)
            self.assertIn("device=Synthetic Test Device\n", result.stdout)
            self.assertIn("256,4097,unfused,10,1.45,29367296\n", result.stdout)
            cases = (
                ("".join(lines[:-1]), sidecar, "missing 1 samples"),
                (raw + lines[1], sidecar, "duplicate sample key"),
                (raw.replace("0,0,unfused", "0,0,fused", 1), sidecar, "unexpected"),
                (raw.replace(",1.0\r\n", ",nan\r\n", 1), sidecar, "latency"),
                (raw.replace(",1.0\r\n", ",0\r\n", 1), sidecar, "latency"),
                (
                    raw.replace(",1.0\r\n", ",3.45e39\r\n", 1),
                    sidecar,
                    "CSV line 2: latency outside CUDA batch time range",
                ),
                (raw, sidecar.replace("benchmark=complete\n", ""), "metadata"),
                (raw, sidecar.replace("atol=2e-5", "atol=1"), "atol"),
            )
            for input_csv, input_metadata, error in cases:
                with self.subTest(error=error):
                    csv_path.write_text(input_csv, newline="")
                    metadata_path.write_text(input_metadata)
                    result = subprocess.run(command, text=True, capture_output=True)
                    self.assertEqual(result.returncode, 1)
                    self.assertEqual(result.stdout, "")
                    self.assertIn(error, result.stderr)


if __name__ == "__main__":
    unittest.main()
