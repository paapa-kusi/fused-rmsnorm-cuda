"""Build the offline explorer from the committed physical T4 capture."""

import argparse
import csv
import json
import math
import re
from html import escape
from pathlib import Path
from string import Template

HERE = Path(__file__).resolve().parent
CAPTURE = HERE.parent / "evidence/tesla-t4-colab-2026-12-06"
OUTPUT = HERE / "explorer.html"
LANDING = HERE.parent / ".github/ci/pages-index.html"
CANDIDATE = "candidate_vector"
BASELINE = "torch_native"


def load_json(name):
    return json.loads((CAPTURE / name).read_text(encoding="utf-8"))


def json_lines(name):
    return [json.loads(line) for line in (CAPTURE / name).read_text(encoding="utf-8").splitlines()]


def key(row):
    # Capture, physical device and FP16 are fixed by the invocation and receipt.
    return (int(row["case"]), int(row["rows"]), int(row["width"]), row["mode"], row["method"])


def index_rows(rows, row_key):
    indexed = {}
    for row in rows:
        identity = row_key(row)
        if identity in indexed:
            raise ValueError(f"Duplicate evidence identity {identity}")
        indexed[identity] = row
    return indexed


def is_qualified(timing, parity, samples):
    return (
        int(timing["n"]) == samples
        and int(timing["unresolved"]) == 0
        and parity["residual_exact"] is True
        and parity["changed_input_exact"] is True
        and 0 <= parity["max_tolerance_fraction"] <= 1
    )


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"Invalid measured value {value!r}")
    return number


def collect_comparison(case, mode, timing, parity, samples):
    cell = (case["case"], case["rows"], case["width"], mode)
    packed, baseline = (timing[(*cell, method)] for method in (CANDIDATE, BASELINE))
    checks = [parity[(*cell, method)] for method in (CANDIDATE, BASELINE)]
    if not all(is_qualified(row, check, samples) for row, check in zip((packed, baseline), checks)):
        raise ValueError(f"Comparison {cell} lacks resolved timings or parity")
    return {
        "shape": f'{case["rows"]}×{case["width"]}',
        "mode": mode,
        "latency": [[positive(row[field]) for field in ("p50_us", "p95_us")] for row in (baseline, packed)],
        "ratio": positive(packed["paired_median_eager_api_over_vector"]),
        "toleranceFractions": [check["max_tolerance_fraction"] for check in reversed(checks)],
    }


def build_payload():
    invocation = load_json("invocation.json")
    receipt = load_json("receipt.json")
    plan = invocation["plan"]
    device = receipt["device"]
    if (receipt["origin"], receipt["status"], receipt["pid"], receipt["protocol"], device["name"], plan["dtype"]) != (
        "physical-run", "completed", invocation["pid"], plan["protocol"], plan["device"]["name"], "float16"
    ):
        raise ValueError("Expected matching completed physical FP16 receipt and invocation")
    with (CAPTURE / "summary.csv").open(newline="", encoding="utf-8") as stream:
        timing = index_rows(csv.DictReader(stream), key)
    parity = index_rows(json_lines("parity.jsonl"), key)
    protocol = plan["timing"]
    samples = protocol["rounds_per_mode_and_shape"]
    exclusions = json_lines("parity-exclusions.jsonl")
    excluded = {(row["case"], row["rows"], row["width"], row["method"]) for row in exclusions}
    if any((*identity[:3], identity[-1]) in excluded for identity in timing):
        raise ValueError("An excluded method appears in the timing matrix")
    optional = load_json("arm-eligibility.json")
    capture_notes = (CAPTURE / "README.md").read_text(encoding="utf-8")
    return {
        "device": device["name"],
        "comparisons": [
            collect_comparison(case, mode, timing, parity, samples)
            for case in plan["matrix"] for mode in plan["modes"]
        ],
        "optional": {method: optional[method]["status"] for method in ("vllm_cuda", "liger_rms")},
        "conditions": {
            "GPU": f'{device["name"]} · SM{"".join(map(str, device["capability"]))}',
            "Driver": re.search(r"driver ([\d.]+)\.", capture_notes)[1],
            "CUDA / Torch": f'{device["torch_cuda"]} / {device["torch"]}',
            "L2 / eviction": f'{device["l2_bytes_specification"] // (1 << 20)} MiB / {protocol["eviction_buffer_bytes"] // (1 << 20)} MiB',
            "Timed rounds": f"{samples} matched",
        },
        "protocol": {
            "Calls or replays per sample": protocol["calls_or_replays_per_sample"],
            "Warmup": f'{protocol["warmups_per_arm_and_mode"]} per arm and mode',
            "Timing processes": protocol["timing_processes_per_invocation"],
        },
        "tolerances": re.search(r"within ([\d.]+) \+ ([\d.]+) \* abs", plan["reference"]).groups(),
        "nsight": load_json("ncu/summary.json"),
    }


def render(payload):
    shapes = dict.fromkeys(row["shape"] for row in payload["comparisons"])
    options = "\n".join(
        f'<option value="{escape(shape)}"{" selected" if shape == "4096×8192" else ""}>'
        f'{escape(shape.replace("×", " × "))}</option>' for shape in shapes
    )
    template = Template((HERE / "explorer.template.html").read_text(encoding="utf-8"))
    return template.substitute(
        shapes=options,
        t4=escape(payload["device"]),
        evidence=json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c"),
    )


def render_landing(payload):
    cell, = (row for row in payload["comparisons"]
             if (row["shape"], row["mode"]) == ("4096×8192", "eager"))
    baseline, packed = (arm[0] for arm in cell["latency"])
    profile, = (row for row in payload["nsight"] if row["method"] == CANDIDATE)
    template = Template((HERE / "proof.template.html").read_text(encoding="utf-8"))
    return template.substitute(
        ratio=f'{cell["ratio"]:.3f}',
        device=escape(payload["device"]),
        rounds=escape(payload["conditions"]["Timed rounds"]),
        baseline=f"{baseline:.3f}",
        packed=f"{packed:.3f}",
        baseline_text=f"{baseline:,.3f}",
        packed_text=f"{packed:,.3f}",
        peak=f'{profile["nominal_peak_percent"]:.2f}',
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check the generated HTML is current")
    args = parser.parse_args()
    payload = build_payload()
    for path, html in ((OUTPUT, render(payload)), (LANDING, render_landing(payload))):
        if not args.check:
            path.write_text(html, encoding="utf-8")
        elif path.read_text(encoding="utf-8") != html:
            parser.error(f"{path.name} is stale. Run python3 -B showcase/build_explorer.py")


if __name__ == "__main__":
    main()
