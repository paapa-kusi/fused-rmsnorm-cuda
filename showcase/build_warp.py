"""Recompute the supplied RTX 2070 warp-shuffle experiment without running CUDA."""
from collections import defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import median

from build_crossover import MODES, ROOT, SHAPES, distributions, shape_label

CAPTURE = ROOT / "evidence/rtx2070-fp32-warp-2026-12-06"
OUTPUT = ROOT / "showcase/warp-intervention.html"
PROTOCOL = "warp-variant-protocol.md"
PROTOCOL_SHA = "b8ac98cc52060a0710edd349a7020692adfb1760f301d69f1afeb31b79be52b2"
KERNEL_SHA = "503ecb3e5dcef2893e0b0229ee0e31fce95972fa5a4f487d6d2ab67f1b7b3454"
HARNESS_SHA = "93da33a32824a13fee280ba3ce230b742a96f3f84e7a13f73675350b935803a6"
FINGERPRINTS = {
    2211: "b4a390b647494858fc7d09814f5def69fb80184b93ff548701860c249da25351",
    2212: "298d6e46239c8805be414e00fdbc772b0c835768f12a63fb06158a77bd5c8e31",
    2213: "df404c84a5bcd400d7f2f1c66aa6b2374b1c7d28c2ca4cf2f35816369f920ff3",
}
FRESH_SHAPES = ((13, 3072), (63, 4097))
WARP_SHAPES = (*SHAPES, *FRESH_SHAPES)
TARGETS = ((1, 4096), (7, 4097))
ADOPTION_THRESHOLD = 1.05
REGRESSION_FLOOR = 0.97


def _warp_row(shape, mode, group):
    pairs = [pair for cell in group for pair in cell["pairs"]]
    ratios = [pair["original"] / pair["warp"] for pair in pairs]
    return {
        "shape": shape, "mode": mode, "n": len(pairs), "ratio": median(ratios),
        "original": median(pair["original"] for pair in pairs),
        "warp": median(pair["warp"] for pair in pairs),
        "process_ratios": [cell["ratio"] for cell in group],
        "wins": sum(ratio > 1 for ratio in ratios),
    }


def _warp_gate(rows):
    graph_targets = {row["shape"]: row["ratio"] for row in rows
                     if row["mode"] == "graph" and row["shape"] in TARGETS}
    passes_floor = all(row["ratio"] >= REGRESSION_FLOOR for row in rows)
    return {
        "graph_targets": graph_targets, "passes_floor": passes_floor,
        "passes": passes_floor and all(ratio >= ADOPTION_THRESHOLD for ratio in graph_targets.values()),
        "worst_eager": min(row["ratio"] for row in rows if row["mode"] == "eager"),
    }


def results(directory):
    if sha256((directory / PROTOCOL).read_bytes()).hexdigest() != PROTOCOL_SHA:
        raise ValueError("Warp protocol fingerprint mismatch")
    cells = distributions(directory, FINGERPRINTS, WARP_SHAPES, "warp",
                          arms=("original", "warp"), kernel_sha=KERNEL_SHA)
    groups = defaultdict(list)
    for cell in cells:
        groups[cell["shape"], cell["mode"]].append(cell)
    rows = [_warp_row(shape, mode, groups[shape, mode]) for shape, mode in product(WARP_SHAPES, MODES)]
    return {
        "rows": rows, "processes": len(FINGERPRINTS), "pairs": sum(cell["n"] for cell in cells),
        **_warp_gate(rows),
        "max_pair_difference": max(cell["gpu_difference"] for cell in cells),
        "max_cpu_difference": max(cell["reference_difference"] for cell in cells),
    }


def table(rows, mode):
    out = []
    for row in rows:
        if row["mode"] != mode:
            continue
        low, high = min(row["process_ratios"]), max(row["process_ratios"])
        out.append(f"""<tr><th scope="row">{shape_label(row['shape'])}</th>
<td>{row['original']:.3f}</td><td>{row['warp']:.3f}</td><td><strong>{row['ratio']:.4f}×</strong></td>
<td>{low:.4f}–{high:.4f}×</td><td>{row['wins']}/{row['n']}</td></tr>""")
    return f"""<p class="scroll-hint">Swipe or use arrow keys to see all columns.</p>
<div class="scroll table-scroll" tabindex="0" role="region" aria-label="{mode.title()} results"><table>
<caption>{mode.title()} batches across three process runs. Arm medians are in µs/call.</caption>
<thead><tr><th scope="col">Shape</th><th scope="col">Original fused</th><th scope="col">Warp-shuffle fused</th>
<th scope="col">Paired ratio</th><th scope="col">Process median range</th><th scope="col">Warp wins</th></tr></thead>
<tbody>{''.join(out)}</tbody></table></div>"""


def render():
    data = results(CAPTURE)
    first, second = (data["graph_targets"][shape] for shape in TARGETS)
    receipt_links = "".join(
        f'<li><a href="../evidence/{CAPTURE.name}/warp-{seed}.jsonl">Run {seed} JSONL</a> '
        f'<code>{digest}</code></li>' for seed, digest in FINGERPRINTS.items()
    )
    verdict = "adopt" if data["passes"] else "no-go"
    floor_status = "passed" if data["passes_floor"] else "failed"
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Warp-shuffle intervention | RTX 2070 FP32</title>
<link rel="stylesheet" href="styles.css">
<style>
:root{{color-scheme:dark;background:#14171b;color:#eef1f5;font:16px/1.6 system-ui,sans-serif}}
body{{background:inherit;color:inherit;font:inherit}}main{{max-width:920px;margin:auto;padding:2.4rem 1.25rem 3rem}}
a{{color:#91d7ef}}h1{{font-size:clamp(2rem,6vw,3.35rem);line-height:1.08;letter-spacing:normal;font-weight:700;margin:.35rem 0 1rem}}
h2{{font-size:1.5rem;line-height:inherit;letter-spacing:normal;margin:2rem 0 .4rem}}p,ul{{max-width:76ch}}strong{{color:#fff}}
.decision{{border-left:3px solid #ffbf7b;padding-left:.85rem;color:#f8dbc0}}.scroll{{overflow:auto}}
table{{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}}
td,th{{padding:.55rem .75rem;border-bottom:1px solid #3b4450;text-align:left}}
caption{{padding:.5rem 0;white-space:normal;text-align:left;color:#b9c6d2}}
code{{overflow-wrap:anywhere;color:#cbdbe8}}small{{color:#bac9d6}}
</style>
<main class="warp-study">
<nav class="page-nav" aria-label="Related evidence"><a href="fusion-crossover.html">Fusion crossover</a><a href="dispatch-holdout.html">Dispatch holdout</a></nav>
<h1>Warp shuffles helped a little. The adoption gate failed.</h1>
<p class="decision"><strong>{verdict.upper()}</strong> on Paapa’s Windows RTX 2070. The warp-shuffle variant reached
<strong>{first:.4f}×</strong> at 1 × 4096 and <strong>{second:.4f}×</strong> at 7 × 4097 under CUDA Graph replay.
The frozen adoption rule required at least {ADOPTION_THRESHOLD:.2f}× on each shape.</p>
<p>The variant replaces the original block-wide shared-memory reduction stages with two warp-shuffle
reductions and two block synchronization barriers. The measurement compares the two reduction implementations within the FP32 fused path.
The individual contribution of synchronization remains unmeasured.</p>
<section aria-labelledby="sequence">
<h2 id="sequence">Three experiments on the same RTX 2070</h2>
<ol>
  <li><a href="fusion-crossover.html">Original split vs. fused</a> (288 pairs). Fusion helped in eager mode.
  The graph result reversed on small shapes, while fusion still won at 128 × 4096.</li>
  <li><a href="dispatch-holdout.html">Frozen row-count dispatch rule</a> (432 pairs). The rule failed
  its graph gate on new shapes. The analysis compared branch choices from measured timings and
  did not measure selector overhead.</li>
  <li><strong>Original fused vs. warp-shuffle fused</strong> ({data['pairs']} pairs).
  The reduction rewrite improved the two target graph medians and fell short of the adoption threshold.</li>
</ol>
<p>1,152 paired CUDA event batches across nine process runs, three per experiment. The comparisons use different
arms or shapes and remain separate. Batch pairs are repeated observations on one GPU.</p>
</section>
<section aria-labelledby="results">
<h2 id="results">All six intervention shapes</h2>
<p>Each shape and mode has 36 matched pairs, 12 per process. The arms alternate order and each arm batch
contains 80 calls. Ratios are medians of original/warp latency computed within each pair. Values above
1× favor the warp variant. The 0.97× per-shape floor {floor_status}. The worst eager ratio was
{data['worst_eager']:.4f}×. The new shapes were 13 × 3072 and 63 × 4097.</p>
{table(data['rows'], 'graph')}
{table(data['rows'], 'eager')}
</section>
<h2>What was checked</h2>
<p>Before capture, both GPU residual buffers agreed byte-for-byte and the host independently checked every
residual element against rounded FP32 x + r. The host checked normalization from the validated residual.
Maximum paired GPU normalized-output absolute difference was {data['max_pair_difference']:.3g};
maximum CPU reference error was {data['max_cpu_difference']:.3g}. Graph rows repeat preflight values.
The harness did not read back graph outputs separately.</p>
<p>Eager event intervals can include gaps between Python-fed launches. Graph intervals cover one replay
of 80 operations. The receipts identify RTX 2070, SM75 and CUDA Driver API 13000. Clocks, WDDM state
and in-run telemetry are absent. The performance claim is limited to these two custom FP32 fused kernels.</p>
<h2>Provenance and reproduction</h2>
<p><a href="../evidence/{CAPTURE.name}/{PROTOCOL}">Supplied frozen protocol</a>
<code>{PROTOCOL_SHA}</code>. The digest verifies the protocol bytes. Paapa reported that the protocol was frozen before capture.
The supplied harness hash is <code>{HARNESS_SHA}</code> and compiled source hash is <code>{KERNEL_SHA}</code>.
The harness itself is retained locally outside the showcase because it contains a host-specific path.
It hard-codes seed 2027. The exact seed substitutions for these 2211–2213 receipts were not supplied.</p>
<ul>{receipt_links}</ul>
<p>Rebuild this page with <code>python3 -B showcase/build_warp.py</code>.</p>
</main></html>
"""


if __name__ == "__main__":
    OUTPUT.write_text(render(), encoding="utf-8")
