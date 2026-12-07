"""Build the static RMSNorm showcase from the benchmark CLI, not hand-entered numbers."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
import app  # benchmark protocol and validation
LABELS = ["rows", "width", "path", "samples", "median_us_per_call", "estimated_logical_bytes_per_call"]


def _payload_metadata(lines):
    metadata = {}
    for line in lines:
        if line == ",".join(LABELS):
            break
        key, separator, value = line.partition("=")
        if not separator or key in metadata:
            raise ValueError("Invalid report metadata")
        metadata[key] = value
    return metadata


def benchmark_payload(report):
    lines = iter(report.splitlines())
    source = next(lines, "")
    if source not in ("source=simulated", "source=supplied_cuda_event_csv"):
        raise ValueError("Unrecognized benchmark report source")
    metadata = _payload_metadata(lines)
    data = {}
    for shape in csv.DictReader(StringIO(",".join(LABELS) + "\n" + "\n".join(lines))):
        rows, width = int(shape["rows"]), int(shape["width"])
        path = shape["path"]
        count = int(shape["samples"])
        latency = float(shape["median_us_per_call"])
        traffic = int(shape["estimated_logical_bytes_per_call"])
        shape_paths = data.setdefault(f"{rows}x{width}", {})
        if min(rows,width,count,traffic) <= 0 or path not in ("fused","unfused") or path in shape_paths or not 0 < latency < math.inf:
            raise ValueError("Malformed benchmark row")
        shape_paths[path] = {"median": latency, "logicalBytes": traffic, "samples": count}
    if not data or any(set(paths) != {"fused","unfused"} for paths in data.values()):
        raise ValueError("Benchmark report does not contain complete pairs")
    return {"source": source.split("=")[1], "metadata": metadata, "shapes": data}



def _verify_manifest_files(directory, manifest):
    for path_name in ("build-run.cmd", "parity-stderr.txt"):
        if sha256((directory / path_name).read_bytes()).hexdigest() != manifest["sha256"][path_name]:
            raise ValueError(f"Evidence fingerprint mismatch: {path_name}")
    for path_name in ("src/rmsnorm.cu", "src/reference.hpp"):
        if sha256((REPO / path_name).read_bytes()).hexdigest() != manifest["source_sha256"][path_name]:
            raise ValueError(f"Captured source no longer matches checkout: {path_name}")



def _measured_runs(directory, manifest):
    runs = []
    for i in range(1, 4):
        timings, metadata = directory / f"timings-{i}.csv", directory / f"metadata-{i}.txt"
        run = app.load_run(timings, metadata)
        if (run[2], run[3]) != (manifest["sha256"][timings.name], manifest["sha256"][metadata.name]):
            raise ValueError(f"Capture fingerprint mismatch: {i}")
        if run[1]["device"] != manifest["gpu"] or run[1]["sm"] != manifest["compute_capability"].replace(".", "") or run[1]["toolkit"] != manifest["nvcc"]:
            raise ValueError(f"Reported hardware does not match capture manifest: {i}")
        runs.append(run)
    return runs


def _measured_shapes(pair_ab, pair_bc):
    shapes, capture_details, ratios = {}, {}, []
    for a, b in zip(pair_ab["shapes"], pair_bc["shapes"]):
        rows, width = a["rows"], a["width"]
        shape_key = f"{rows}x{width}"
        table = []
        for run in a["captures"] + [b["captures"][1]]:
            unfused, fused = (run[f"{path}_us_per_call"]["median"] for path in app.PATHS)
            ratio = unfused / fused
            ratios.append(ratio)
            table.append({"unfused": unfused, "fused": fused, "ratio": ratio,
                          "pairedMedianRatio": run["paired_ratio_unfused_over_fused"]["median"],
                          "fasterBatches": run["fused_faster_batches"], "batches": app.ROUNDS})
        shapes[shape_key] = {
            path: {"median": table[0][path], "logicalBytes": rows*width*bytes_per_element, "samples": app.ROUNDS}
            for path, bytes_per_element in (("unfused", 28), ("fused", 24))
        }
        capture_details[shape_key] = table
    return shapes, capture_details, ratios


def measured_payload(directory):
    manifest = json.loads((directory / "capture.json").read_text())
    if manifest["same_host_sequential_processes"] != 3 or manifest["parity"] != "passed":
        raise ValueError("Measured showcase requires three completed captures and parity")
    _verify_manifest_files(directory, manifest)
    runs = _measured_runs(directory, manifest)
    pair_ab = app.compare_runs(runs[0], runs[1])
    pair_bc = app.compare_runs(runs[1], runs[2])
    app.compare_runs(runs[0], runs[2])  # validate pairwise non-duplication
    shapes, capture_details, ratios = _measured_shapes(pair_ab, pair_bc)
    return {
        "source": "measured_local_rtx2070",
        "metadata": pair_ab["metadata"],
        "shapes": shapes,
        "captures": capture_details,
        "evidence": {"date": manifest["observed_utc_date"], "host": manifest["host"],
                     "driver": manifest["driver_version"], "captureCount": len(runs),
                     "minRatio": min(ratios), "maxRatio": max(ratios),
                     "wins": sum(ratio > 1 for ratio in ratios), "comparisons": len(ratios)},
    }


def render(template, payload):
    if template.count("<!-- BENCHMARK_DATA -->") != 1:
        raise ValueError("Expected one benchmark placeholder")
    safe = json.dumps(payload, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    return template.replace("<!-- BENCHMARK_DATA -->", safe)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--capture", type=Path, help="directory containing the checked-in measured capture")
    parser.add_argument("--output", type=Path,
                        help="HTML path (keep it beside styles.css and lab.js)")
    args = parser.parse_args()
    if bool(args.csv) != bool(args.metadata):
        parser.error("supply --csv and --metadata together")
    if args.capture and args.csv:
        parser.error("--capture is distinct from --csv/--metadata")
    if args.capture:
        payload = measured_payload(args.capture)
    else:
        command = [sys.executable, "-B", str(HERE.parent / "app.py")]
        command += ["validate", str(args.csv), "--metadata", str(args.metadata)] if args.csv else ["demo"]
        payload = benchmark_payload(subprocess.check_output(command, text=True))
    document = render((HERE / "template.html").read_text(), payload)
    target = args.output or HERE / ("measured.html" if args.capture else "supplied-run.html" if args.csv else "index.html")
    target.write_text(document, encoding="utf-8")


if __name__ == "__main__":
    main()
