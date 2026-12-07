"""Render the supplied Windows FP32 RTX 2070 capture using only the stdlib."""

from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
from itertools import product

ROOT = Path(__file__).resolve().parents[1]
CAPTURE = ROOT / "evidence/rtx2070-fp32-crossover-2026-12-06"
OUTPUT = ROOT / "showcase/fusion-crossover.html"
HOLDOUT = ROOT / "evidence/rtx2070-fp32-holdout-2026-12-06"
HOLDOUT_OUTPUT = ROOT / "showcase/dispatch-holdout.html"
HOLDOUT_PROTOCOL = "dispatch-holdout-protocol.md"
HOLDOUT_PROTOCOL_SHA = "dd1a03ddbf1f000d03c2fada67615fe64dd41298a2ed5ae6a2464df608fa3890"
HOLDOUT_HARNESS_SHA = "f819e5d5ec470950b5682881411f169c295df154feda99868d8835392f3cbf4b"
HOLDOUT_FINGERPRINTS = {
    2141: "138af4a1cdbc8d5267fc8d8d378c67da74d6f3b4752a837fe17c41229291abed",
    2142: "ced6046d57e84ac6f5308a7df373f9e8e4e37e3fa4999ceb413cbf0e1ca25261",
    2143: "8ed38f23aac7edf1a928727f2c588ea3f03e0dc7a98f3d5579811be20c71bd33",
}
HOLDOUT_SHAPES = ((3, 3072), (12, 4097), (24, 3072), (48, 4097), (64, 2048), (96, 3072))
FINGERPRINTS = {
    2027: "dff6ec92e90e7a87f7480485529f28fcfa976aa4eb7c3d2230a5a0da0295f09c",
    2028: "1d16e3b28dc4beac5a37b17c71ae4214882049d4296bf5f2fa2a299eebbed14a",
    2029: "519580b48d681cf72072b7a461a7ee6e6c151ba3b460034fa53c6a14a760808a",
}
HARNESS_SHA = "e36035cf95f2182377dcc471e60c55c8ab5177bf57e87ea848792b19edff1d7e"
KERNEL_SHA = "cf1472d5f5d0a80b16fee259c2cc8fb5932ca3b087ff630d9bfccca59b1c5dc6"
SHAPES = ((1, 4096), (7, 4097), (16, 4096), (128, 4096))
MODES = ("eager", "graph")
ARMS = ("split", "fused")


def describe(values):
    ordered = sorted(values)
    n = len(ordered)
    return (median(ordered), *(ordered[math.ceil(q * n) - 1] for q in (0.90, 0.95)))


def _capture_records(path, fingerprint, seed, kernel_sha, expected_cells):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != fingerprint:
        raise ValueError(f"Capture fingerprint mismatch: {path.name}")
    header, *records = (json.loads(line) for line in raw.splitlines())
    if header != {
        "device": "NVIDIA GeForce RTX 2070", "sm": [7, 5], "driver_api": 13000,
        "kernel_sha256": kernel_sha, "dtype": "fp32", "seed": seed, "calls": 80, "pairs": 12,
    }:
        raise ValueError(f"Unexpected capture metadata: {path.name}")
    keys = [((record["rows"], record["width"]), record["mode"]) for record in records]
    if len(keys) != len(expected_cells) or set(keys) != expected_cells:
        raise ValueError(f"Expected every shape in both modes: {path.name}")
    return header["pairs"], zip(keys, records)


def _checked_pairs(pairs, arms, count, path):
    if len(pairs) != count:
        raise ValueError(f"Expected complete timing pairs: {path.name}")
    for i, pair in enumerate(pairs):
        order = arms if i % 2 == 0 else arms[::-1]
        if tuple(pair) != order or any(not math.isfinite(v) or v <= 0 for v in pair.values()):
            raise ValueError(f"Invalid pair order or duration: {path.name}")
    return pairs


def _capture_cell(record, shape, mode, seed, arms, count, path):
    baseline, candidate = arms
    pairs = _checked_pairs(record["pairs"], arms, count, path)
    ratios = [pair[baseline] / pair[candidate] for pair in pairs]
    return {
        "shape": shape, "mode": mode, "seed": seed, "n": len(pairs),
        baseline: describe([pair[baseline] for pair in pairs]),
        candidate: describe([pair[candidate] for pair in pairs]),
        "ratio": median(ratios), "wins": sum(ratio > 1 for ratio in ratios), "pairs": pairs,
        "gpu_difference": record["gpu_pair_max_abs"], "reference_difference": record["cpu_ref_max_abs"],
    }


def distributions(directory, fingerprints=FINGERPRINTS, shapes=SHAPES, prefix="run",
                  *, arms=ARMS, kernel_sha=KERNEL_SHA):
    expected_cells = set(product(shapes, MODES))
    cells = []
    for seed, fingerprint in fingerprints.items():
        path = directory / f"{prefix}-{seed}.jsonl"
        count, records = _capture_records(path, fingerprint, seed, kernel_sha, expected_cells)
        cells.extend(_capture_cell(row, shape, mode, seed, arms, count, path) for (shape, mode), row in records)
    return cells


def shape_label(shape):
    return f"{shape[0]} × {shape[1]}"


def ratio_range(cells):
    values = [cell["ratio"] for cell in cells]
    return f"{min(values):.3f}–{max(values):.3f}×"


def plot(cells, shape, mode):
    group = [cell for cell in cells if (cell["shape"], cell["mode"]) == (shape, mode)]
    # The log axis makes a ratio and its reciprocal equally far from 1×.
    positions = [50 + 50 * math.log2(cell["ratio"]) / math.log2(2.25) for cell in group]
    dots = "".join(
        f'<i class="dot {mode}" style="--x:{position:.3f}%;--y:{9 + 7 * index}px"></i>'
        for index, position in enumerate(positions)
    )
    return f'<div class="plot" aria-hidden="true">{dots}</div><b>{ratio_range(group)}</b>'


def table_group(cells, shape):
    rows = []
    for mode in MODES:
        group = [cell for cell in cells if (cell["shape"], cell["mode"]) == (shape, mode)]
        for cell in group:
            latency = lambda arm: " / ".join(f"{v:.2f}" for v in cell[arm])
            rows.append(f"""<tr><th scope="row">{mode.title()} {cell['seed']}</th>
<td>{latency('split')}</td><td>{latency('fused')}</td>
<td>{cell['ratio']:.3f}×</td><td>{cell['wins']} / {cell['n']}</td></tr>""")
    label = shape_label(shape)
    return f"""<details><summary>{label}</summary>
<p class="scroll-hint">Swipe or use arrow keys to see all columns.</p>
<div class="table-scroll" tabindex="0" role="region" aria-label="{label} per-run batch distributions"><table>
<caption>{label} per-run batch distributions. Times in µs/call, shown as median / p90 / p95.</caption>
<thead><tr><th scope="col">Mode and seed</th><th scope="col">Split</th><th scope="col">Fused</th>
<th scope="col">Paired ratio</th><th scope="col">Fused wins</th></tr></thead>
<tbody>{''.join(rows)}</tbody>
</table></div></details>"""


def render():
    cells = distributions(CAPTURE)
    grouped = {(shape, mode): [c for c in cells if (c["shape"], c["mode"]) == (shape, mode)]
               for shape in SHAPES for mode in MODES}
    eager = ratio_range(grouped[((1, 4096), "eager")])
    graph = ratio_range(grouped[((1, 4096), "graph")])
    control = ratio_range(grouped[((128, 4096), "graph")])
    plot_rows = "\n".join(
        f"""<tr><th scope="row">{shape_label(shape)}</th>
<td>{plot(cells, shape, 'eager')}</td><td>{plot(cells, shape, 'graph')}</td></tr>"""
        for shape in SHAPES
    )
    tables = "\n".join(table_group(cells, shape) for shape in SHAPES)
    receipts = "\n".join(
        f'<li><a href="../evidence/{CAPTURE.name}/run-{seed}.jsonl">Run {seed} JSONL</a> '
        f'<code>{fingerprint}</code></li>'
        for seed, fingerprint in FINGERPRINTS.items()
    )
    reference_error = max(cell["reference_difference"] for cell in cells)
    gpu_error = max(cell["gpu_difference"] for cell in cells)
    return f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>When fusion helps | RTX 2070 replay study</title>
<link rel="stylesheet" href="styles.css">
<style>
.study {{ max-width: 960px; padding-bottom: 3rem; }}
.study header {{ padding: clamp(2.5rem, 8vw, 6rem) 0 1.5rem; }}
.study h1 {{ max-width: 12ch; font-size: clamp(2.8rem, 8.5vw, 6.2rem); }}
.study h2 {{ margin-top: 2.2rem; }}
.study figure {{ margin: 1.4rem 0; padding: clamp(.75rem, 3vw, 1.5rem); border: 1px solid var(--border);
  border-radius: 16px; background: var(--surface); }}
.study figcaption, .study caption {{ color: var(--muted); text-align: left; margin-bottom: .65rem; }}
.study table {{ width: 100%; border-collapse: collapse; text-align: left; }}
.study th, .study td {{ border-top: 1px solid var(--border); padding: .5rem .35rem; vertical-align: middle; }}
.study td {{ font-family: var(--mono); }}
.study .ratio-table {{ table-layout: fixed; }}
.study .ratio-table th:first-child {{ width: 25%; }}
.study .ratio-table td b {{ font-size: clamp(.69rem, 1.6vw, .89rem); }}
.study .plot {{ height: 31px; margin: .15rem .3rem; position: relative; background: #202e3b;
  border-radius: .35rem; }}
.study .plot::before {{ content: ""; position: absolute; left: 50%; top: 0; bottom: 0;
  border-left: 1px dashed var(--muted); }}
.study .dot {{ position: absolute; left: var(--x); top: var(--y); margin: -3px;
  width: 6px; height: 6px; border-radius: 100%; padding: 0; background: var(--accent); }}
.study .dot.graph {{ background: var(--warm); }}
.study details {{ margin: .65rem 0; }}
.study .table-scroll {{ overflow-x: auto; }}
.study .table-scroll table {{ min-width: 500px; font-size: .86rem; }}
.study code {{ display: inline; }}
.study blockquote {{ border-left: 3px solid var(--accent); margin-left: 0; padding-left: 1rem; }}
</style>
<main class="shell study">
  <header>
    <p class="eyebrow">Kernel Lab · Windows capture · December 6, 2026</p>
    <h1>When fusion helps</h1>
    <p class="lede">Residual add and RMSNorm on one RTX 2070. The same custom FP32 CUDA kernels
    change rank with launch mode and tensor shape.</p>
  </header>
  <p>At <strong>1 × 4096</strong>, the per-run paired speed ratios were <strong>{eager}</strong> in eager mode
  and <strong>{graph}</strong> in CUDA Graph replay. At <strong>128 × 4096</strong>, fusion won again
  under graph replay at <strong>{control}</strong>. Check both modes before choosing a fused or split
  path for a workload.</p>
  <figure>
    <figcaption>Median of paired split ÷ fused event times. The dashed line marks 1× on each log scale.
    Points to its right favor fusion. Each point represents one process and each range spans three processes.</figcaption>
    <table class="ratio-table">
      <thead><tr><th scope="col">Rows × width</th><th scope="col">Eager</th><th scope="col">CUDA Graph</th></tr></thead>
      <tbody>{plot_rows}</tbody>
    </table>
  </figure>
  <p class="page-nav"><a href="dispatch-holdout.html">See how the frozen selector performed on six fresh shapes</a></p>
  <h2>Absolute times and tails</h2>
  <p>Each seed, shape and mode has 12 alternating split-first and fused-first pairs. Each sample is
  an 80-call batch average per path. The 288 pairs are grouped by process. Medians average the two middle
  samples when needed. P90 and P95 use nearest rank, so P95 is the sample maximum at N = 12.</p>
  {tables}
  <h2>Measurement scope</h2>
  <ul>
    <li>Paapa ran the captures through Dot on Windows using an NVIDIA GeForce RTX 2070 (SM75).
    Receipts report CUDA Driver API 13000. The supplied harness uses CUDA Driver API events and stream
    graphs with an SM75 CUBIN compiled by the Ollama-bundled NVRTC 13.</li>
    <li>Eager batches are fed by Python and CUDA events can include gaps between host submissions.
    Graph batches replay a captured sequence. Both reuse the same buffers. Exact driver build,
    WDDM scheduling state, clocks and in-run telemetry were not recorded.</li>
    <li>Eager parity checks compared split and fused residual bytes and normalized outputs.
    Their maximum normalized-output absolute difference was {gpu_error:.0f}. The largest CPU
    RMSNorm reference error was {reference_error:.3g} absolute. That reference reused the GPU residual,
    so it does not independently validate residual addition. Graph records repeat eager parity values.</li>
    <li>This capture compares custom FP32 kernels. PyTorch, FP16, request latency and model impact
    were outside its scope.</li>
  </ul>
  <h2>Raw evidence</h2>
  <p>The three JSONL files are copied byte-for-byte. The supplied harness identifies seed 2027 in source.
  The launcher variants for seeds 2028 and 2029 were not supplied. The harness has a local path and
  is retained outside this showcase. Its SHA-256 is <code>{HARNESS_SHA}</code>.
  The receipts identify the compiled source by SHA-256 <code>{KERNEL_SHA}</code>. The kernel definitions
  come from <code>063c82c:src/rmsnorm.cu</code>.</p>
  <ul>{receipts}</ul>
  <p>Rebuild from the checkout root with <code>python3 -B showcase/build_crossover.py</code>.
  The builder verifies the capture fingerprints and recomputes these distributions from raw pairs.</p>
  <details>
    <summary>Résumé draft</summary>
    <blockquote>Measured custom FP32 CUDA residual-add and RMSNorm on an RTX 2070 across four shapes
    and three process runs. At 1 × 4096, fusion delivered {eager} paired-median speedup over the split
    path in eager launch, while split won on CUDA Graph replay.</blockquote>
  </details>
  <p class="page-nav"><a href="measured.html">View the earlier RTX 2070 capture</a></p>
</main>
</html>
"""


def _holdout_row(shape, mode, pairs):
    selected = "split" if mode == "graph" and shape[0] < 32 else "fused"
    ratios = {arm: [pair[arm] / pair[selected] for pair in pairs] for arm in ARMS}
    return {
        "shape": shape, "mode": mode, "selected": selected, "n": len(pairs),
        "median_us": {arm: median(pair[arm] for pair in pairs) for arm in ARMS},
        "ratios": {arm: median(ratios[arm]) for arm in ARMS},
        "wins": {arm: sum(ratio > 1 for ratio in ratios[arm]) for arm in ARMS},
    }, ratios


def _holdout_rows(cells):
    grouped = defaultdict(list)
    for cell in cells:
        grouped[cell["mode"], cell["shape"]].extend(cell["pairs"])
    rows, pooled_graph = [], {arm: [] for arm in ARMS}
    for mode, shape in product(MODES, HOLDOUT_SHAPES):
        row, ratios = _holdout_row(shape, mode, grouped[mode, shape])
        rows.append(row)
        if mode == "graph":
            for arm, values in ratios.items():
                pooled_graph[arm].extend(values)
    return rows, pooled_graph


def _holdout_gate(rows, pooled_graph):
    graph = [row for row in rows if row["mode"] == "graph"]
    paired_medians = {arm: median(values) for arm, values in pooled_graph.items()}
    worst = {arm: min(row["ratios"][arm] for row in graph) for arm in ARMS}
    return {
        "pooled_graph": paired_medians, "worst_graph": worst,
        "passes": all(paired_medians[arm] > 1.02 and worst[arm] >= 1 / 1.03 for arm in ARMS),
    }


def holdout_results(directory):
    protocol = (directory / HOLDOUT_PROTOCOL).read_bytes()
    if sha256(protocol).hexdigest() != HOLDOUT_PROTOCOL_SHA:
        raise ValueError("Frozen holdout protocol fingerprint mismatch")
    cells = distributions(directory, HOLDOUT_FINGERPRINTS, HOLDOUT_SHAPES, "holdout")
    rows, pooled_graph = _holdout_rows(cells)
    return {
        "rows": rows, "pairs": sum(cell["n"] for cell in cells), "graph_pairs": len(pooled_graph["fused"]),
        **_holdout_gate(rows, pooled_graph),
        "gpu_difference": max(cell["gpu_difference"] for cell in cells),
        "reference_difference": max(cell["reference_difference"] for cell in cells),
    }


def holdout_table(results, mode):
    rows = []
    for row in results["rows"]:
        if row["mode"] != mode:
            continue
        split, fused = (row["median_us"][arm] for arm in ARMS)
        vs_split, vs_fused = (row["ratios"][arm] for arm in ARMS)
        rows.append(f"""<tr><th scope="row">{shape_label(row['shape'])}</th><td>{row['selected']}</td>
<td>{split:.3f}</td><td>{fused:.3f}</td><td>{vs_split:.4f}×</td><td>{vs_fused:.4f}×</td></tr>""")
    return f"""<p class="scroll-hint">Swipe or use arrow keys to see all columns.</p>
<div class="table-scroll" tabindex="0" role="region" aria-label="{mode.title()} table">
<table class="capture-table"><caption>36 matched batch pairs per shape across three processes.
Per-arm medians in µs/call. Ratios are medians of paired fixed-baseline ÷ selected times.</caption>
<thead><tr><th scope="col">Rows × width</th><th scope="col">Selected</th><th scope="col">Split µs</th>
<th scope="col">Fused µs</th><th scope="col">vs always split</th><th scope="col">vs always fused</th></tr></thead>
<tbody>{''.join(rows)}</tbody>
</table></div>"""


def _holdout_links():
    checksums = [(HOLDOUT_PROTOCOL, HOLDOUT_PROTOCOL_SHA)] + [
        (f"holdout-{seed}.jsonl", fingerprint) for seed, fingerprint in HOLDOUT_FINGERPRINTS.items()
    ]
    return "\n".join(
        f'<li><a href="../evidence/{HOLDOUT.name}/{name}">{name}</a> <code>{fingerprint}</code></li>'
        for name, fingerprint in checksums
    )


def _eager_win_count(rows):
    eager = [row for row in rows if row["mode"] == "eager"]
    eager_wins = sum(row["wins"]["split"] for row in eager)
    eager_n = sum(row["n"] for row in eager)
    return eager_wins, eager_n


def render_holdout():
    results = holdout_results(HOLDOUT)
    calibration_pairs = sum(cell["n"] for cell in distributions(CAPTURE))
    graph = [row for row in results["rows"] if row["mode"] == "graph"]
    win = next(row for row in graph if row["shape"] == (3, 3072))
    loss = min(graph, key=lambda row: row["ratios"]["fused"])
    longer = (1 / loss["ratios"]["fused"] - 1) * 100
    pooled = results["pooled_graph"]
    eager_wins, eager_n = _eager_win_count(results["rows"])
    shape_median = {arm: median(row["ratios"][arm] for row in graph) for arm in ARMS}
    links = _holdout_links()
    return f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Frozen dispatch holdout | RTX 2070 replay study</title>
<link rel="stylesheet" href="styles.css">
<style>
.holdout {{ max-width: 960px; padding-bottom: 3rem; }}
.holdout header {{ padding: clamp(2.5rem, 8vw, 6rem) 0 1.5rem; }}
.holdout h1 {{ max-width: 16ch; font-size: clamp(2.8rem, 8.5vw, 6.2rem); }}
.holdout h2 {{ margin-top: 2.25rem; }}
.holdout .table-scroll {{ overflow-x: auto; margin-bottom: 1.5rem; }}
.holdout .table-scroll table {{ min-width: 540px; }}
.holdout .outcome {{ padding: 1rem 1.1rem; border-left: 3px solid var(--warm);
  background: var(--surface); }}
</style>
<main class="shell holdout">
  <header>
    <p class="eyebrow">Kernel Lab · Windows RTX 2070 · FP32 CUDA</p>
    <h1>Frozen dispatch holdout</h1>
    <p class="lede">A rule learned from the crossover runs faced six fresh shapes. The same graph
    choice helped at 3 × 3072 and hurt at 24 × 3072.</p>
  </header>
  <p class="page-nav"><a href="fusion-crossover.html">Back to the calibration results</a></p>
  <p class="outcome"><strong>Graph gate failed.</strong> The paired selector estimate was
  {pooled['split']:.4f}× versus always split and {pooled['fused']:.4f}× versus always fused.
  The aggregate needed to exceed 1.02× against both. At {shape_label(loss['shape'])}, the selected
  split path took <strong>{longer:.1f}% longer</strong> than always fused by median paired latency,
  also failing the 3% worst-shape limit.</p>

  <h2>CUDA Graph replay</h2>
  <p>The frozen rule selects split below 32 rows and fused otherwise. At {shape_label(win['shape'])},
  its split choice was faster than fused in {win['wins']['fused']} of {win['n']} observed batch pairs.
  At {shape_label(loss['shape'])}, it was faster in {loss['wins']['fused']} of {loss['n']}.
  The width was 3072 in both cases. This rules out this particular row threshold as a release rule.</p>
  {holdout_table(results, 'graph')}
  <p>The aggregate is the pooled median over {results['graph_pairs']} graph batch pairs. Taking the
  median across six shape medians instead gives {shape_median['split']:.4f}× versus always split
  and {shape_median['fused']:.4f}× versus always fused. The pairs are repeated batches from three
  process runs, and both aggregations are descriptive.</p>

  <h2>Eager launches</h2>
  <p>The rule always selects fused in eager mode, where fusion was faster in {eager_wins} of
  {eager_n} observed pairs. Eager outcomes are outside the graph release gate.</p>
  {holdout_table(results, 'eager')}

  <h2>What was measured</h2>
  <ul>
    <li>Paapa ran the captures through Dot on Windows. All three receipts identify an RTX 2070
    (SM75), CUDA Driver API 13000 and the same custom FP32 kernels used in the calibration.
    This comparison includes no PyTorch, FP16 or model timing.</li>
    <li>Each shape and mode has 12 alternating-order pairs per process, with 80 calls per arm
    in a timed batch. The holdout adds {results['pairs']} pairs to {calibration_pairs} calibration
    pairs, for {results['pairs'] + calibration_pairs} pairs across six process runs on one GPU.
    The two experiments are analyzed separately.</li>
    <li>Selector performance is estimated by choosing from already paired split and fused
    timings. The measurements do not include selector overhead. Eager events can include
    Python submission gaps. Clock state, WDDM scheduling and in-run telemetry are absent from
    the supplied timing receipts.</li>
    <li>The supplied holdout harness checks residual equality across split and fused paths and
    checks the residual against FP32-rounded host addition in eager preflight. The CPU
    normalization reference uses that checked GPU residual. Maximum split/fused normalized
    difference was {results['gpu_difference']:.0f}; maximum absolute CPU reference difference
    was {results['reference_difference']:.3g}. Graph records repeat those eager parity values.</li>
  </ul>

  <h2>Frozen protocol and raw evidence</h2>
  <ul>{links}</ul>
  <p>The supplied harness stays outside this showcase because it contains a local path.
  Its SHA-256 is <code>{HOLDOUT_HARNESS_SHA}</code>. The supplied harness source hardcodes seed 2027;
  the launcher variants for seeds 2141–2143 were not supplied. Receipts report the holdout seeds.
  Rebuild the tables from the checkout root with <code>python3 -B showcase/build_crossover.py</code>.</p>
</main>
</html>
"""


if __name__ == "__main__":
    calibration_page, holdout_page = render(), render_holdout()
    OUTPUT.write_text(calibration_page, encoding="utf-8", newline="\n")
    HOLDOUT_OUTPUT.write_text(holdout_page, encoding="utf-8", newline="\n")
