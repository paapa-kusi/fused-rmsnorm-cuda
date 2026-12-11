"""Recompute the historical T4 exhibit from retained raw timing and counter files."""

import csv
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evidence/tesla-t4-colab-2026-12-06"
ARMS = ("torch_native", "candidate_vector")


def timings():
    with (DATA / "timings.csv").open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream)
                if (r["rows"], r["width"], r["mode"]) == ("4096", "8192", "eager")
                and r["method"] in ARMS]
    values = {(r["method"], int(r["round"])): float(r["event_us"]) for r in rows}
    if len(rows) != 240 or values.keys() != {(arm, i) for arm in ARMS for i in range(120)}:
        raise ValueError("Expected 120 unique paired rounds")
    if len({r["pid"] for r in rows}) != 1 or any(r["event_status"] != "resolved" for r in rows):
        raise ValueError("Expected one timing process with resolved CUDA events")
    if not all(math.isfinite(t) and t > 0 for t in values.values()):
        raise ValueError("Invalid CUDA event duration")
    return tuple([values[arm, i] for i in range(120)] for arm in ARMS)


def verify_parity():
    rows = [json.loads(line) for line in (DATA / "parity.jsonl").read_text().splitlines()]
    selected = [r for r in rows if (r["rows"], r["width"], r["mode"]) == (4096, 8192, "eager")
                and r["method"] in ARMS]
    if sorted(r["method"] for r in selected) != sorted(ARMS):
        raise ValueError("Missing parity check")
    for row in selected:
        if not (row["residual_exact"] and row["changed_input_exact"]
                and 0 <= row["max_tolerance_fraction"] <= 1):
            raise ValueError("Archived comparison failed parity")


def bandwidth():
    path = DATA / "ncu/4096x8192-candidate_vector-eager-counters.csv"
    read, write, duration = "dram__bytes_read.sum", "dram__bytes_write.sum", "gpu__time_duration.sum"
    with path.open(newline="") as stream:
        units, launch = csv.DictReader(stream)
    if [units[key] for key in (read, write, duration)] != ["byte", "byte", "ns"]:
        raise ValueError("Unexpected Nsight counter units")
    if "vector_rms<8192>" not in launch["Kernel Name"]:
        raise ValueError("Unexpected Nsight kernel")
    read_bytes, write_bytes, ns = (int(launch[key].replace(",", "")) for key in (read, write, duration))
    if min(read_bytes, write_bytes, ns) <= 0:
        raise ValueError("Missing measured DRAM traffic or duration")
    return (read_bytes + write_bytes) / ns


def percentile(samples, q):
    return sorted(samples)[math.ceil(len(samples) * q) - 1]


def main():
    native, packed = timings()
    verify_parity()
    ratio = median(left / right for left, right in zip(native, packed))
    gb_s = bandwidth()
    page = (ROOT / "index.html").read_text()
    tokens = (f"{ratio:.3f}×", f"{gb_s / 320:.2%}",
              *(f"{percentile(values, .5):,.3f} µs" for values in (native, packed)))
    if any(token not in page for token in tokens):
        raise ValueError("Exhibit differs from the archived hardware results")
    for label, values in zip(("PyTorch eager", "Packed CUDA"), (native, packed)):
        print(f"{label}: p50={percentile(values, .5):,.3f} µs, p95={percentile(values, .95):,.3f} µs")
    print(f"Archived T4: {ratio:.3f}× paired median, {gb_s:.2f} GB/s ({gb_s / 320:.2%} of nominal peak)")


if __name__ == "__main__":
    main()
