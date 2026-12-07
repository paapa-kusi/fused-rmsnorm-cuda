"""Recompute the T4 README table and optionally render an SVG bandwidth plot."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from production.bench_roofline import parse_ncu, summarize
from showcase.build_crossover import describe, distributions, ratio_range

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evidence/tesla-t4-colab-2026-12-06"
POINTS = (("custom_fused", "rms<true>", "Original fused"),
          ("candidate_shuffle", "shuffle_rms", "Warp shuffle"),
          ("candidate_vector", "vector_rms<8192>", "Packed vector"))


def load_timings():
    with (DATA / "timings.csv").open(newline="") as stream:
        rows = [{**row, "case": int(row["case"]), "event_us": float(row["event_us"])}
                for row in csv.DictReader(stream)]
    stats = {(r["case"], r["mode"], r["method"]): r for r in summarize(rows)}
    samples = {(r["case"], r["mode"], r["method"], r["round"]): r["event_us"] for r in rows}
    if len(samples) != len(rows) or len(rows) != 12000:
        raise ValueError("T4 timing capture has duplicate or missing entries")
    return stats, samples


def table_rows(stats, samples):
    for case, shape in ((0, "1×4096"), (9, "4096×8192")):
        for mode in ("eager", "graph"):
            native, packed = ("torch_native", "candidate_vector")
            groups = [stats[case, mode, arm] for arm in (native, packed)]
            times = " | ".join(f'{r["p50_us"]:,.3f} / {r["p95_us"]:,.3f}' for r in groups)
            pairs = [samples[case, mode, native, str(i)] / samples[case, mode, packed, str(i)] for i in range(120)]
            yield f"| {shape} | {mode.capitalize()} | {times} | {median(pairs):.3f}× |"


def bandwidth():
    for method, kernel, label in POINTS:
        path = DATA / "ncu" / f"4096x8192-{method}-eager-counters.csv"
        report = parse_ncu(path.read_text(), 1, expected_kernel_names=(kernel,))
        yield label, report["achieved_dram_gb_s"], report["dram_bytes"]


def plot(points):
    bars = []
    for i, (label, value, _) in enumerate(points):
        y = 55 + 45 * i
        bars.append(f'<text x="8" y="{y+19}">{label}</text>'
                    f'<rect x="110" y="{y}" width="{value*.9:.1f}" height="25" fill="#087f73"/>'
                    f'<text x="{115+value*.9:.1f}" y="{y+19}">{value:.1f} GB/s</text>')
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 500 200" '
            'font-family="sans-serif" font-size="13">'
            '<title>Tesla T4 FP16 4096×8192 eager DRAM bandwidth</title>'
            '<rect width="500" height="200" fill="white"/>'
            '<text x="8" y="25">T4 measured DRAM bandwidth (nominal peak 320 GB/s)</text>'
            '<path d="M398 40v140" stroke="#242933" stroke-dasharray="4 4"/>'
            + "".join(bars) + "</svg>\n")


def archived_tokens():
    cells = distributions(ROOT / "evidence/rtx2070-fp32-crossover-2026-12-06")
    yield from (f"**{ratio_range([r for r in cells if r['shape'] == (1, 4096) and r['mode'] == mode])} {mode}**"
                for mode in ("eager", "graph"))
    for folder, shape, files, count in (
        ("rtx2070-2026-12-03", ("256", "4097", "eager"), ("timings-1", "timings-2", "timings-3"), 10),
        ("rtx2070-win-fp16-2026-12-03", ("128", "4096", "graph"), ("timings", "timings-2", "timings-3"), 12),
    ):
        captures = [archived_capture(folder, file, shape, count) for file in files]
        for label, values in zip(("p50", "p95"), zip(*captures)):
            yield f"{label} {min(values):.4f}–{max(values):.4f} µs/call"


def archived_capture(folder, file, shape, count):
    with (ROOT / "evidence" / folder / (file + ".csv")).open(newline="") as stream:
        times = [float(r["us_per_call"]) for r in csv.DictReader(stream)
                 if (r["rows"], r["width"], r.get("mode", "eager")) == shape and r["path"] == "fused"]
    if len(times) != count:
        raise ValueError(f"Unexpected {folder}/{file} sample count")
    p50, _, p95 = describe(times)
    return p50, p95


def decoder_gain():
    pairs = defaultdict(dict)
    with (DATA / "decoder-timings.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            pairs[row["round"]][row["arm"]] = float(row["event_us"])
    return 100 * (median(p["pytorch_eager"] / p["custom_vector"] for p in pairs.values()) - 1)

def _repeat_events(path):
    groups, rounds = defaultdict(list), defaultdict(dict)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            group = tuple(row[key] for key in ("rows", "width", "mode"))
            arm, duration = row["method"], float(row["event_us"])
            pair = rounds[group].setdefault(row["round"], {})
            if arm in pair or not 0 <= duration < math.inf:
                raise ValueError(f"Duplicate or invalid event in {path}")
            pair[arm] = duration
            groups[(*group, arm)].append(duration)
    return groups, rounds


def _repeat_values(events, pairs, arm, comparison):
    events = sorted(events)
    count = len(events)
    ratios = [p[arm] / p[comparison] for p in pairs.values() if min(p.get(arm, 0), p.get(comparison, 0)) >= .5]
    return [count, *(events[math.ceil(count * q) - 1] for q in (.50, .95, .99)),
            median(ratios) if ratios else None, len(ratios)]


def _verify_repeat_dtype(records, path, comparison):
    groups, rounds = _repeat_events(path)
    keys = ("rows", "width", "mode", "arm")
    if set(groups) != {tuple(row[key] for key in keys) for row in records}:
        raise ValueError(f"Summary does not cover the measured arms in {path}")
    values = ("n", "p50_us", "p95_us", "p99_us", "median_over_candidate", "paired_resolved")
    for row in records:
        group = tuple(row[key] for key in keys)
        derived = _repeat_values(groups[group], rounds[group[:3]], group[-1], comparison)
        expected = [float(row[key]) if row[key] else None for key in values]
        if derived != expected:
            raise ValueError(f"Summary does not match {path}: {group}")


def verify_colab_repeats():
    for folder in sorted((ROOT / "evidence").glob("*-colab-2026-12-07")):
        summary = folder / "summary.csv"
        if summary.is_file():
            with summary.open(newline="") as stream:
                records = list(csv.DictReader(stream))
            for dtype, comparison in (("fp16", "candidate_vector"), ("bf16-storage", "candidate_shuffle")):
                selected = [r for r in records if r["dtype"] == dtype]
                if selected:
                    _verify_repeat_dtype(selected, folder / dtype / "timings.csv", comparison)
        for counter in sorted(folder.glob("ncu-export-*.csv")):
            data = parse_ncu(counter.read_text(), 1)
            peak = 320 if folder.name.startswith("tesla-t4") else 300
            speed = data["achieved_dram_gb_s"]
            print(f"{folder.name}/{counter.name}: {speed:.2f} GB/s ({speed/peak:.2%})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--svg", type=Path)
    args = parser.parse_args()
    report = (ROOT / "README.md").read_text()
    stats, samples = load_timings()
    if any(group["samples"] != 120 for group in stats.values()):
        raise ValueError("T4 capture must contain 120 paired rounds per group")
    rows = list(table_rows(stats, samples))
    if any(row not in report for row in rows):
        raise ValueError("README latency rows do not match raw T4 events")
    points = list(bandwidth())
    (_, original, bytes_before), _, (_, packed, bytes_after) = points
    expected = (f"**{packed:.1f} GB/s ({packed/3.2:.1f}% of nominal peak)**",
                f"{original:.1f} GB/s ({original/3.2:.1f}%)",
                f"{100*(1-bytes_after/bytes_before):.1f}% fewer measured DRAM bytes",
                f"gained {decoder_gain():.1f}%", "120 paired rounds", *archived_tokens())
    if any(value not in report for value in expected):
        raise ValueError("README metrics do not match archived evidence")
    print(*rows, sep="\n")
    for label, value, _ in points:
        print(f"{label}: {value:.2f} GB/s ({value/3.2:.2f}%)")
    print(*archived_tokens(), sep="\n")
    verify_colab_repeats()
    if args.svg:
        args.svg.write_text(plot(points))


if __name__ == "__main__":
    main()
