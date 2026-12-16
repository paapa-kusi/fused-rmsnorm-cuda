"""Recompute the tables behind README.md from the raw L4 captures in evidence/.

    python benchmarks/summarize.py            # print the tables
    python benchmarks/summarize.py --check    # also fail if a README.md table row differs (prose and index.html are not checked)

Medians come from the raw per-call CUDA-event timings (timings.csv), not from the summary files.
"""

import csv
import io
import json
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "evidence/l4-2026-12-11"
HIDDEN = (1024, 2048, 4096, 5120, 8192)
METHODS = ("torch_eager", "torch_compile", "liger", "vllm", "ours", "ours_inplace")


def kernel_medians(dtype):
    cells = {}
    with (EV / f"kernel-{dtype}/timings.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            cells.setdefault((int(r["hidden"]), r["mode"], r["method"]), []).append(float(r["us"]))
    if any(len(v) != 100 for v in cells.values()):
        raise SystemExit("expected 100 timed rounds per cell")
    return {k: median(v) for k, v in cells.items()}


def kernel_table(dtype, mode):
    med = kernel_medians(dtype)
    lines = ["| hidden | " + " | ".join(METHODS) + " |", "|" + "---|" * (len(METHODS) + 1)]
    for h in HIDDEN:
        lines.append(f"| {h} | " + " | ".join(f"{med[h, mode, m]:.0f}" for m in METHODS) + " |")
    return "\n".join(lines), med


def train_table():
    arms = ("stock", "stock2", "ours", "ours2", "liger_norm", "liger_full")
    d = {a: json.loads((EV / f"train/{a}.json").read_text()) for a in arms}
    lines = ["| arm | tokens/s | peak allocated MiB | loss @100 |", "|---|---|---|---|"]
    for a in arms:
        lines.append(f"| {a} | {d[a]['tokens_per_sec']:.0f} | {d[a]['peak_vram_mb']:.0f} | {d[a]['losses'][-1]:.4f} |")
    gap = lambda x, y: max(abs(p - q) for p, q in zip(d[x]["losses"], d[y]["losses"]))
    stock = (d["stock"]["tokens_per_sec"] + d["stock2"]["tokens_per_sec"]) / 2
    ours = (d["ours"]["tokens_per_sec"] + d["ours2"]["tokens_per_sec"]) / 2
    facts = {"speedup": ours / stock, "stock_vs_stock": gap("stock", "stock2"), "ours_vs_stock": gap("ours", "stock"),
             "vram_saved": 1 - d["ours"]["peak_vram_mb"] / d["stock"]["peak_vram_mb"]}
    return "\n".join(lines), facts


def ncu_table():
    rows = csv.DictReader(io.StringIO((EV / "ncu/forward-bf16.csv").read_text()))
    cells = {}
    for r in rows:
        cells.setdefault(int(r["ID"]), {})[r["Metric Name"]] = float(r["Metric Value"].replace(",", ""))
    med = kernel_medians("bf16")
    lines = ["| hidden | DRAM read+write MB | duration µs | % of peak sustained DRAM | timed GB/s (ours, eager) |", "|---|---|---|---|---|"]
    for i, h in enumerate(HIDDEN):
        d = cells[2 * i + 1]  # second launch of each size
        lines.append(f"| {h} | {(d['dram__bytes_read.sum'] + d['dram__bytes_write.sum']) / 1e6:.0f} | "
                     f"{d['gpu__time_duration.sum'] / 1e3:.0f} | {d['dram__throughput.avg.pct_of_peak_sustained_elapsed']:.1f} | "
                     f"{4 * 8192 * h * 2 / med[h, 'eager', 'ours'] / 1e3:.0f} |")
    return "\n".join(lines)


def gradient_table():
    lines = ["| model | norm-input grad: fused / stock failing | norm-weight grad: fused / stock failing |", "|---|---|---|"]
    for name, f in (("SmolLM2-135M", "diag-smollm2-135m"), ("Qwen2.5-0.5B", "diag-qwen2.5-0.5b")):
        k = json.loads((EV / f"gradients/{f}.json").read_text())["kernel_isolation"]
        cell = lambda t: f"{k[t]['fused']['failing']} / {k[t]['stock']['failing']} of {k[t]['fused']['elements']:,}"
        lines.append(f"| {name} | {cell('dx')} | {cell('dgamma')} |")
    return "\n".join(lines)


def main():
    blocks = {}
    for dtype in ("bf16", "fp16"):
        for mode in ("eager", "graph"):
            blocks[f"{dtype} {mode}, median µs per call (8192 rows)"] = kernel_table(dtype, mode)[0]
    train, facts = train_table()
    blocks["SmolLM2-360M BF16 training, 100 steps"] = train
    blocks["Nsight Compute, BF16 forward kernel"] = ncu_table()
    blocks["Gradient error vs FP64 truth, real batches (BF16 yardstick)"] = gradient_table()
    for title, table in blocks.items():
        print(f"### {title}\n{table}\n")
    print(json.dumps(facts, indent=1))
    if "--check" in sys.argv:  # every row of the README's tables must be a row recomputed above
        readme = (ROOT / "README.md").read_text()
        quoted = [line for line in readme.splitlines() if line.startswith("| ") and line.count("|") > 3]
        known = {line for table in blocks.values() for line in table.splitlines()}
        stale = [line for line in quoted if line not in known and not line.startswith("| hidden") and "---" not in line]
        if stale:
            raise SystemExit("README rows that do not match the recomputed tables:\n" + "\n".join(stale))


if __name__ == "__main__":
    main()
