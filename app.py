"""Validate and summarize raw RMSNorm benchmark results."""

import argparse
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re
import statistics
import sys


HEADER = ["rows", "width", "repeat", "order", "path", "us_per_call"]
SHAPES = [(rows, width) for rows in (1, 16, 256) for width in (1, 255, 1024, 4097)]
ROUNDS = 10
CALLS_PER_SAMPLE = 100
MAX_TIMING_BYTES = 256 * 1024
MAX_METADATA_BYTES = 16 * 1024
# The harness converts a finite binary32 event time in milliseconds to µs/call.
MAX_US_PER_CALL = float.fromhex("0x1.fffffep127") * 1000 / CALLS_PER_SAMPLE
PATHS = ("unfused", "fused")
LATENCY = re.compile(r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
PROTOCOL = {
    "protocol": "rmsnorm-v1",
    "seed": "2027",
    "epsilon": "1e-5",
    "atol": "2e-5",
    "rtol": "2e-5",
    "warmup_per_path": "20",
    "rounds": str(ROUNDS),
    "calls_per_sample": str(CALLS_PER_SAMPLE),
    "parity": "passed",
    "benchmark": "complete",
}
DEVICE_FIELDS = {
    "device": r"[^\x00-\x1f\x7f]+",
    "sm": r"[1-9][0-9]{1,2}",
    "driver_api": r"[1-9][0-9]+",
    "runtime": r"[1-9][0-9]+",
    "toolkit": r"[1-9][0-9]*\.[0-9]+\.[0-9]+",
}


def sample_keys():
    for rows, width in SHAPES:
        for repeat in range(ROUNDS):
            for order in range(2):
                yield rows, width, repeat, order, PATHS[(repeat + order) % 2]


def read_samples(stream):
    reader = csv.reader(stream, strict=True)
    if next(reader, None) != HEADER:
        raise ValueError("invalid timing CSV header")
    expected = {tuple(map(str, key)): key for key in sample_keys()}
    samples = {}
    for record in reader:
        if len(record) != len(HEADER):
            raise ValueError(f"CSV line {reader.line_num}: expected six fields")
        if (key := expected.pop(tuple(record[:-1]), None)) is None:
            raise ValueError(f"CSV line {reader.line_num}: unexpected or duplicate sample key")
        if not LATENCY.fullmatch(record[-1]):
            raise ValueError(f"CSV line {reader.line_num}: invalid latency")
        latency = float(record[-1])
        if not 0 < latency <= MAX_US_PER_CALL:
            raise ValueError(f"CSV line {reader.line_num}: latency outside CUDA batch time range")
        rows, width, repeat, _, path = key
        samples.setdefault((rows, width, path), [0.0] * ROUNDS)[repeat] = latency
    if expected:
        raise ValueError(f"incomplete timing CSV: missing {len(expected)} samples")
    return samples


def read_metadata(stream):
    metadata = {}
    for line in stream:
        key, separator, value = line.rstrip("\r\n").partition("=")
        if not separator or key in metadata:
            raise ValueError("malformed or duplicate metadata field")
        metadata[key] = value
    if metadata.keys() != PROTOCOL.keys() | DEVICE_FIELDS.keys():
        raise ValueError("missing or unexpected metadata fields")
    for key, expected in PROTOCOL.items():
        if metadata[key] != expected:
            raise ValueError(f"metadata field {key} must be {expected}")
    for key, pattern in DEVICE_FIELDS.items():
        if not metadata[key].strip() or not re.fullmatch(pattern, metadata[key]):
            raise ValueError(f"invalid metadata field {key}")
    return metadata


def simulated_csv():
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(HEADER)
    for key in sample_keys():
        # Arbitrary values for testing the parser and median calculation.
        writer.writerow((*key, 1 + key[2] / 10))
    stream.seek(0)
    return stream


def write_report(samples, metadata=None):
    print("source=simulated" if metadata is None else "source=supplied_cuda_event_csv")
    if metadata is not None:
        for key in (*DEVICE_FIELDS, *PROTOCOL):
            print(f"{key}={metadata[key]}")
    print("rows,width,path,samples,median_us_per_call,estimated_logical_bytes_per_call")
    for rows, width in SHAPES:
        for path in PATHS:
            latencies = samples[rows, width, path]
            # Each element contributes six FP32 accesses in fused and seven in unfused.
            logical_bytes = rows * width * 4 * (6 if path == "fused" else 7)
            median = statistics.median(latencies)
            print(f"{rows},{width},{path},{len(latencies)},{median:.9g},{logical_bytes}")



def read_capture_input(path, limit, label):
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{label} exceeds the capture size limit")
    return data


def load_run(timing_file, metadata_file):
    raw = read_capture_input(timing_file, MAX_TIMING_BYTES, "timing CSV")
    sidecar = read_capture_input(metadata_file, MAX_METADATA_BYTES, "metadata")
    samples = read_samples(io.StringIO(raw.decode("utf-8"), newline=""))
    metadata = read_metadata(io.StringIO(sidecar.decode("utf-8")))
    return samples, metadata, sha256(raw).hexdigest(), sha256(sidecar).hexdigest()


def distribution(values):
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "median": statistics.median(ordered),
        "p90_nearest_rank": ordered[math.ceil(0.9 * len(ordered)) - 1],
        "max": ordered[-1],
    }


def _paired_capture(samples, rows, width):
    unfused = samples[rows, width, "unfused"]
    fused = samples[rows, width, "fused"]
    ratios = [u / f for u, f in zip(unfused, fused)]
    if not all(math.isfinite(ratio) for ratio in ratios):
        raise ValueError("paired latency ratio out of range")
    deltas = [u - f for u, f in zip(unfused, fused)]
    return {
        "paired_batches": len(deltas),
        "unfused_us_per_call": distribution(unfused),
        "fused_us_per_call": distribution(fused),
        "paired_delta_us_unfused_minus_fused": distribution(deltas),
        "paired_ratio_unfused_over_fused": distribution(ratios),
        "fused_faster_batches": sum(delta > 0 for delta in deltas),
        "paired_ties": sum(delta == 0 for delta in deltas),
    }


def _compare_shape(first, second, rows, width):
    per_run = [_paired_capture(run[0], rows, width) for run in (first, second)]
    sign1, sign2 = (r["paired_delta_us_unfused_minus_fused"]["median"] for r in per_run)
    return {
        "rows": rows,
        "width": width,
        "same_direction_in_both_captures": (sign1 > 0 and sign2 > 0) or (sign1 < 0 and sign2 < 0),
        "captures": per_run,
    }


def compare_runs(first, second):
    """Report same-device effects, retaining both capture results rather than pooling."""
    if first[1] != second[1]:
        raise ValueError("capture metadata differ; compare only runs with identical reported device and protocol")
    if first[2] == second[2]:
        raise ValueError("timing inputs are byte-identical; provide two independent captures")
    # Reject the same timing values even if a duplicate file was reordered or re-encoded.
    if first[0] == second[0]:
        raise ValueError("captures contain identical timings; provide two independent captures")
    rows_out = [_compare_shape(first, second, rows, width) for rows, width in SHAPES]
    return {
        "source": "supplied_cuda_event_csv",
        "provenance": "Validated file format and reported metadata; hashes identify inputs, not device authenticity or capture independence.",
        "method": "Within each capture, pair by shape and repeat. Ratios above one favor fused. p90 is nearest rank on batch averages, not per-call tail latency. Two captures are reported separately; sign agreement is descriptive, not a confidence claim.",
        "metadata": first[1],
        "input_fingerprints": [
            {"timing_sha256": run[2], "metadata_sha256": run[3]} for run in (first, second)
        ],
        "shapes": rows_out,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="report deterministic simulated samples")
    validate = commands.add_parser("validate", help="validate a complete CUDA run and report medians")
    validate.add_argument("csv", type=Path)
    validate.add_argument("--metadata", type=Path, required=True)
    compare = commands.add_parser("compare", help="compare two independently captured CUDA runs on the same device")
    compare.add_argument("csv_a", type=Path)
    compare.add_argument("csv_b", type=Path)
    compare.add_argument("--metadata-a", type=Path, required=True)
    compare.add_argument("--metadata-b", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            write_report(read_samples(simulated_csv()))
        elif args.command == "validate":
            samples, metadata, _, _ = load_run(args.csv, args.metadata)
            write_report(samples, metadata)
        else:
            first = load_run(args.csv_a, args.metadata_a)
            second = load_run(args.csv_b, args.metadata_b)
            print(json.dumps(compare_runs(first, second), indent=2, allow_nan=False))
    except OSError:
        print("error: unable to read capture input", file=sys.stderr)
        return 1
    except UnicodeError:
        print("error: capture input must be UTF-8", file=sys.stderr)
        return 1
    except (ValueError, csv.Error) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
