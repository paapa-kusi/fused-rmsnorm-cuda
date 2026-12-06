"""Verify the measured warp intervention report without importing CUDA."""
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "showcase"))
from build_warp import CAPTURE, PROTOCOL, render, results  # noqa: E402


class WarpShowcaseTest(unittest.TestCase):
    def test_holdout_decision_recomputes_from_pairs(self):
        summary = results(CAPTURE)
        self.assertEqual(summary["pairs"], 432)
        self.assertEqual(summary["processes"], 3)
        self.assertFalse(summary["passes"])
        self.assertTrue(summary["passes_floor"])
        self.assertAlmostEqual(summary["graph_targets"][(1, 4096)], 1.0154954435298706)
        self.assertAlmostEqual(summary["graph_targets"][(7, 4097)], 1.02904493931086)
        self.assertAlmostEqual(summary["worst_eager"], 0.9871081790142566)
        self.assertEqual(summary["max_pair_difference"], 4.76837158203125e-7)

    def test_generated_page_is_reproducible(self):
        self.assertEqual(render(), (ROOT / "showcase/warp-intervention.html").read_text(encoding="utf-8"))

    def test_protocol_mutation_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            for receipt in CAPTURE.iterdir():
                shutil.copyfile(receipt, target / receipt.name)
            protocol = target / PROTOCOL
            protocol.write_bytes(protocol.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "protocol fingerprint mismatch"):
                results(target)
