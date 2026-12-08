"""Recompute the archived L4 FP32 backward receipt and the cold-cache byte/launch model.

Stdlib only; reads checked-in evidence and prints derived numbers. Nothing here is a GPU
measurement: timing statistics are recomputed from the archived CSV, and every byte or
microsecond figure labelled "model" is an arithmetic bound, not an observation.

Usage: python3 -I docs/research/prototypes/backward-traffic/model.py [repo_root]
"""

import csv
import hashlib
import math
import statistics
import sys
from pathlib import Path

F32 = 4
L4_PEAK_BYTES_PER_S = 300e9  # NVIDIA Ada whitepaper, L4 column (cited in the L4 evidence README)
BUDGET = 0.8
L4_SMS = 58  # device__attribute_multiprocessor_count in the archived L4 Nsight export
CURRENT_ROWS_PER_TILE = 32  # rows_per_tile in fused_rmsnorm_cuda/kernel_training.cu
RECEIPT = "evidence/nvidia-l4-colab-2026-12-07"


def lower_bound(m, n):
    """Cold-cache compulsory bytes: read s, dy, dr_out, weight, inverse; write dx, dr, dgamma."""
    return 5 * m * n * F32 + 2 * n * F32 + m * F32


def current_wheel(m, n):
    """backward_rows + gamma_partials + gamma_finish, each tensor touched once per kernel."""
    tiles = math.ceil(m / CURRENT_ROWS_PER_TILE)
    rows = 5 * m * n * F32 + n * F32 + m * F32  # read s, dy, dr_out, w, inv; write dx, dr
    partials = 2 * m * n * F32 + m * F32 + tiles * n * F32  # re-read dy, s, inv; write partials
    finish = tiles * n * F32 + n * F32
    return rows + partials + finish, 3


def pytorch_eager(m, n):
    """PyTorch 2.14.1: grad-input kernel, non-partials gamma kernel, input-buffer add."""
    grad_input = 3 * m * n * F32 + n * F32 + m * F32  # read dy, X, gamma, rstd; write dX
    gamma = 2 * m * n * F32 + m * F32 + n * F32  # read dy, X, rstd; write dgamma
    accumulate = 3 * m * n * F32  # dX + dr_out -> buffer, returned for both x and r
    return grad_input + gamma + accumulate, 3


def fused(m, n, programs):
    """One kernel writes dx, dr and one FP32 dgamma partial row per program; one finish kernel."""
    rows = 5 * m * n * F32 + n * F32 + m * F32 + programs * n * F32
    finish = programs * n * F32 + n * F32
    return rows + finish, 2


def model_us(nbytes):
    return nbytes / (BUDGET * L4_PEAK_BYTES_PER_S) * 1e6


def nearest_rank(values, q):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def verify_hashes(root):
    sums = {}
    for line in (root / RECEIPT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        sums[name] = digest
    for name in ("backward/timings.csv", "backward/parity.json"):
        actual = hashlib.sha256((root / RECEIPT / name).read_bytes()).hexdigest()
        if sums.get(name) != actual:
            raise SystemExit(f"hash mismatch for {name}")
        print(f"sha256 ok  {name}  {actual}")


def receipt_stats(root):
    by_round = {}
    by_arm = {}
    with (root / RECEIPT / "backward/timings.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            value = float(row["event_us"])  # elapsed_ms * 125 = mean us per call over 8 calls
            by_arm.setdefault(row["arm"], []).append(value)
            by_round.setdefault(int(row["round"]), {})[row["arm"]] = value
    for arm, values in sorted(by_arm.items()):
        print(f"{arm:16s} n={len(values)} p50={nearest_rank(values, .5):.3f} "
              f"p95={nearest_rank(values, .95):.3f} us/call")
    ratios = [pair["pytorch_eager"] / pair["custom_training"] for pair in by_round.values()]
    print(f"paired pytorch/custom median={statistics.median(ratios):.3f} "
          f"custom-slower rounds={sum(r < 1 for r in ratios)}/{len(ratios)}")
    return nearest_rank(by_arm["custom_training"], .5), nearest_rank(by_arm["pytorch_eager"], .5)


def print_model(m, n, label):
    print(f"\n{label}: M={m} N={n}  (cold-cache model, {BUDGET:.0%} of 300 GB/s)")
    rows = [("lower bound", lower_bound(m, n), None), ("current wheel", *current_wheel(m, n)),
            ("pytorch eager", *pytorch_eager(m, n)), (f"fused P={L4_SMS}", *fused(m, n, L4_SMS)),
            (f"fused P={2 * L4_SMS}", *fused(m, n, 2 * L4_SMS))]
    for name, nbytes, launches in rows:
        print(f"  {name:16s} {nbytes:>14,d} B  {model_us(nbytes):9.2f} us  launches={launches}")
    return dict((name, nbytes) for name, nbytes, _ in rows)


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    verify_hashes(root)
    custom_p50, pytorch_p50 = receipt_stats(root)
    model = print_model(128, 4096, "receipt shape")
    current, eager = model["current wheel"], model["pytorch eager"]
    print(f"  measured custom p50 / current-wheel model time = {custom_p50 / model_us(current):.2f}x")
    print(f"  model ranks custom faster (fewer bytes, equal launches): {current < eager}; "
          f"measured custom faster: {custom_p50 < pytorch_p50}")
    for programs in (L4_SMS, 2 * L4_SMS):
        saving = current - model[f"fused P={programs}"]
        print(f"  fused saving at P={programs}: {saving:,d} B = {model_us(saving):.2f} us model (+1 launch)")
    big = print_model(65536, 4096, "Large shape (no backward receipt exists)")
    print(f"  modeled traffic ratio current/fused = {big['current wheel'] / big[f'fused P={L4_SMS}']:.3f}x "
          f"(limit M->inf: {(7 + 2 / CURRENT_ROWS_PER_TILE) / 5:.4f}x)")


if __name__ == "__main__":
    main()
