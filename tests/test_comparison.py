"""Paired comparison tests use intentionally fabricated captures, not GPU evidence."""
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import app


def capture(fused_adjustment, reverse=False):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(app.HEADER)
    keys = list(app.sample_keys())
    for key in reversed(keys) if reverse else keys:
        repeat, path = key[2], key[4]
        latency = 10 + repeat * 10
        if path == "fused":
            latency += fused_adjustment + (repeat % 2) * 2
        writer.writerow((*key, latency))
    return stream.getvalue().encode()


class PairedRunComparisonTest(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.folder = Path(self.scratch.name)
        self.a, self.b = (self.folder / f"{name}.csv" for name in ("a", "b"))
        self.meta_a, self.meta_b = (self.folder / f"{name}.txt" for name in ("a", "b"))
        self.a.write_bytes(capture(-4))
        self.b.write_bytes(capture(-5, reverse=True))
        self.metadata = "".join(f"{key}={value}\n" for key, value in {
            **app.PROTOCOL, "device": "Synthetic Test Device",
            "sm": "75", "driver_api": "12000", "runtime": "12000", "toolkit": "12.0.0",
        }.items())
        for path in (self.meta_a, self.meta_b):
            path.write_text(self.metadata)

    def run_comparison(self):
        return subprocess.run([
            sys.executable, "-B", "app.py", "compare", str(self.a), str(self.b),
            "--metadata-a", str(self.meta_a), "--metadata-b", str(self.meta_b),
        ], text=True, capture_output=True)

    def test_explicit_pairs_sorted_by_repeat_across_reordered_csv(self):
        result = self.run_comparison()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual("supplied_cuda_event_csv", report["source"])
        self.assertIn("not device authenticity", report["provenance"])
        self.assertEqual(len(report["shapes"]), 12)
        self.assertEqual(report["input_fingerprints"][1]["timing_sha256"],
                         hashlib.sha256(self.b.read_bytes()).hexdigest())
        shape = report["shapes"][0]
        one, two = shape["captures"]
        self.assertEqual(one["unfused_us_per_call"], {"min": 10, "median": 55, "p90_nearest_rank": 90, "max": 100})
        self.assertEqual(one["paired_delta_us_unfused_minus_fused"],
                         {"min": 2, "median": 3, "p90_nearest_rank": 4, "max": 4})
        self.assertEqual(two["paired_delta_us_unfused_minus_fused"]["median"], 4)
        self.assertEqual(two["fused_faster_batches"], 10)
        self.assertTrue(shape["same_direction_in_both_captures"])

    def test_rejects_reordered_copy_and_different_device(self):
        self.b.write_bytes(capture(-4, reverse=True))
        result = self.run_comparison()
        self.assertEqual(result.returncode, 1)
        self.assertFalse(result.stdout)
        self.assertIn("identical timings", result.stderr)
        self.b.write_bytes(capture(-5))
        self.meta_b.write_text(self.metadata.replace("Synthetic Test Device", "Another Device"))
        result = self.run_comparison()
        self.assertEqual(result.returncode, 1)
        self.assertFalse(result.stdout)
        self.assertIn("metadata differ", result.stderr)
