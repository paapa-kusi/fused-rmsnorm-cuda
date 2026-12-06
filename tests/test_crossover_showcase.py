"""Check the supplied RTX 2070 timing snapshot without CUDA."""
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "showcase"))
from build_crossover import CAPTURE, HOLDOUT, distributions, holdout_results, render, render_holdout  # noqa: E402


class CrossoverShowcaseTest(unittest.TestCase):
    def test_complete_receipts_and_crossover(self):
        cells = distributions(CAPTURE)
        self.assertEqual(len(cells), 24)
        self.assertEqual(sum(cell["n"] for cell in cells), 288)
        eager = [cell for cell in cells if cell["shape"] == (1, 4096) and cell["mode"] == "eager"]
        self.assertAlmostEqual(eager[0]["ratio"], 1.9434115361091422)
        graph = [cell for cell in cells if cell["shape"] == (1, 4096) and cell["mode"] == "graph"]
        self.assertTrue(all(cell["ratio"] < 1 for cell in graph))

    def test_page_is_reproducible(self):
        self.assertEqual(render(), (ROOT / "showcase/fusion-crossover.html").read_text(encoding="utf-8"))

    def test_missing_or_changed_receipt_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            for path in CAPTURE.glob("*.jsonl"):
                shutil.copyfile(path, target / path.name)
            receipt = target / "run-2027.jsonl"
            receipt.write_bytes(receipt.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                distributions(target)
            receipt.unlink()
            with self.assertRaises(FileNotFoundError):
                distributions(target)

    def test_frozen_holdout_gate_fails_for_pooled_median_and_shape_regression(self):
        results = holdout_results(HOLDOUT)
        self.assertEqual(results["pairs"], 432)
        self.assertEqual(results["graph_pairs"], 216)
        self.assertFalse(results["passes"])
        self.assertAlmostEqual(results["pooled_graph"]["fused"], 1)
        self.assertAlmostEqual(results["pooled_graph"]["split"], 1.0538773220034787)
        loss = next(row for row in results["rows"] if row["shape"] == (24, 3072) and row["mode"] == "graph")
        self.assertEqual((loss["selected"], loss["n"]), ("split", 36))
        self.assertAlmostEqual(loss["ratios"]["fused"], .9073014574123436)

    def test_holdout_page_is_reproducible(self):
        self.assertEqual(render_holdout(), (ROOT / "showcase/dispatch-holdout.html").read_text(encoding="utf-8"))

    def test_holdout_rejects_changed_frozen_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            for receipt in HOLDOUT.iterdir():
                shutil.copyfile(receipt, target / receipt.name)
            protocol = target / "dispatch-holdout-protocol.md"
            protocol.write_bytes(protocol.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "protocol fingerprint mismatch"):
                holdout_results(target)
