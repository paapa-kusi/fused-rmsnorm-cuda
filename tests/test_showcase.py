"""Keep the static snapshot bound to the same CLI as the benchmark."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "showcase"))
from build import benchmark_payload, measured_payload, render  # noqa: E402


class ShowcaseEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.report = subprocess.check_output([sys.executable, "-B", str(ROOT / "app.py"), "demo"], text=True)

    def test_generated_document_matches_cli(self):
        payload = benchmark_payload(self.report)
        self.assertEqual("simulated", payload["source"])
        self.assertEqual(12, len(payload["shapes"]))
        self.assertEqual(
            {"median": 1.45, "logicalBytes": 16 * 1024 * 24, "samples": 10},
            payload["shapes"]["16x1024"]["fused"],
        )
        template = (ROOT / "showcase/template.html").read_text()
        self.assertEqual(render(template, payload), (ROOT / "showcase/index.html").read_text())

    def test_report_with_missing_path_fails(self):
        with self.assertRaisesRegex(ValueError, "complete pairs"):
            benchmark_payload("\n".join(self.report.splitlines()[:-1]))

    def test_device_name_is_never_executable_markup(self):
        template = '<script type="application/json"><!-- BENCHMARK_DATA --></script>'
        rendered = render(template, {"metadata":{"device":"</script><img src=x>"}})
        self.assertEqual(1, rendered.count("</script>"))
        self.assertNotIn("<img", rendered)
        self.assertIn("\\u003c", rendered)


class MeasuredShowcaseTest(unittest.TestCase):
    directory = ROOT / "evidence/rtx2070-2026-12-03"

    def test_measured_page_is_exact_capture_output(self):
        receipt = measured_payload(self.directory)
        evidence = receipt["evidence"]
        self.assertEqual(receipt["source"], "measured_local_rtx2070")
        self.assertEqual((evidence["wins"], evidence["comparisons"], evidence["captureCount"]), (36, 36, 3))
        self.assertAlmostEqual(evidence["minRatio"], 1.165, places=3)
        self.assertAlmostEqual(evidence["maxRatio"], 2.157, places=3)
        self.assertEqual(len(receipt["captures"]["16x1024"]), 3)
        self.assertAlmostEqual(receipt["captures"]["16x1024"][1]["ratio"], 2.157, places=3)
        template = (ROOT / "showcase/template.html").read_text()
        self.assertEqual(render(template, receipt), (ROOT / "showcase/measured.html").read_text())

    def test_capture_changed_but_still_structurally_valid_fails_fingerprint(self):
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / "capture"
            shutil.copytree(self.directory, copy)
            csv_file = copy / "timings-1.csv"
            raw = csv_file.read_bytes()
            # A trailing newline conversion leaves a valid CSV but changes the artifact.
            modified = raw.replace(b"\r\n", b"\n") if b"\r\n" in raw else raw.replace(b"\n", b"\r\n")
            self.assertNotEqual(modified, raw)
            csv_file.write_bytes(modified)
            with self.assertRaisesRegex(ValueError, "Capture fingerprint mismatch: 1"):
                measured_payload(copy)
