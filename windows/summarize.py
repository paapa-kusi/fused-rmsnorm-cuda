"""Validate the paired Windows FP16 CUDA capture and summarize every shape."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import sys
from pathlib import Path
from statistics import median

SHAPES = tuple(itertools.product((1, 16, 128), (255, 1024, 2048, 4096)))
MODES = ("eager", "graph")
FIELDS = ("rows", "width", "mode", "round", "order", "path", "us_per_call")
EXPECTED = set(itertools.product(SHAPES, MODES, range(12), (0, 1)))


def _bounded_bytes(path, limit):
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("capture input exceeds size limit")
    return raw


def _read_metadata(raw):
    meta = {}
    for line in raw.decode("utf-8").splitlines():
        name, value = line.split("=", 1)
        if name in meta:
            raise ValueError("duplicate metadata field")
        meta[name] = value
    fixed = dict(protocol="win-sm75-fp16-v1", device="NVIDIA GeForce RTX 2070", sm="75",
                 rounds="12", calls_per_batch="16", parity="passed",
                 parity_buffer_pairs="96", benchmark="complete")
    if any(meta.get(k) != v for k, v in fixed.items()):
        raise ValueError("wrong GPU, protocol, or missing successful parity and capture")
    error = float(meta["max_fp16_output_error"])
    if not math.isfinite(error) or error < 0:
        raise ValueError("invalid parity error")
    return error


def _checked_timing(row, seen):
    shape = (int(row["rows"]), int(row["width"]))
    mode, rnd, order = row["mode"], int(row["round"]), int(row["order"])
    key = (shape, mode, rnd, order)
    path = "fused" if (rnd + order) % 2 else "split"
    if None in row:
        raise ValueError("unexpected CSV field")
    value = float(row["us_per_call"])
    if key not in EXPECTED or key in seen or row["path"] != path or not math.isfinite(value) or value <= 0:
        raise ValueError(f"invalid, unpaired, or duplicate row: {key}")
    return key, path, value


def _read_timings(raw):
    seen, timings = set(), {}
    with io.StringIO(raw.decode("utf-8"), newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or []) != FIELDS:
            raise ValueError("invalid CSV header")
        for row in reader:
            key, path, value = _checked_timing(row, seen)
            shape, mode, _, _ = key
            seen.add(key)
            timings.setdefault((shape, mode, path), []).append(value)
    if seen != EXPECTED:
        raise ValueError("incomplete paired capture")
    return timings



def read_capture(csv_path, metadata_path):
    timings, error, _ = _load_capture(csv_path, metadata_path)
    return timings, error


def _load_capture(csv_path, metadata_path):
    csv_raw = _bounded_bytes(csv_path, 256 * 1024)
    meta_raw = _bounded_bytes(metadata_path, 16 * 1024)
    hashes = {path.name: hashlib.sha256(raw).hexdigest()
              for path, raw in ((csv_path, csv_raw), (metadata_path, meta_raw))}
    return _read_timings(csv_raw), _read_metadata(meta_raw), hashes


def _timing_row(suffix, shape, mode, timings):
    split, fused = (median(timings[(shape, mode, p)]) for p in ("split", "fused"))
    ratio = split / fused
    if not all(math.isfinite(value) and value > 0 for value in (split, fused, ratio)):
        raise ValueError("capture timing ratio out of range")
    return dict(capture=suffix[1:] or "1", rows=shape[0], width=shape[1], mode=mode,
                split_us=split, fused_us=fused, split_over_fused=ratio)


def summarize(directory):
    paths = ("", "-2", "-3")
    source = Path(__file__).with_name("rmsnorm_win_fp16.cu")
    hashes = {source.name: hashlib.sha256(source.read_bytes()).hexdigest()}
    rows, maximum = [], 0
    for suffix in paths:
        csv_path, meta = (directory / f"timings{suffix}.csv",
                          directory / f"metadata{suffix}.txt")
        timings, error, capture_hashes = _load_capture(csv_path, meta)
        hashes.update(capture_hashes)
        maximum = max(maximum, error)
        for shape, mode in itertools.product(SHAPES, MODES):
            rows.append(_timing_row(suffix, shape, mode, timings))
    stats = {}
    for mode in MODES:
        ratios = [r["split_over_fused"] for r in rows if r["mode"] == mode]
        stats[mode] = dict(count=len(ratios), fusion_wins=sum(v > 1 for v in ratios),
                           min_ratio=min(ratios), median_ratio=median(ratios), max_ratio=max(ratios))
    return dict(protocol="win-sm75-fp16-v1", timings=3*len(EXPECTED), max_fp16_error=maximum,
                parity_buffer_pairs=3*96, ratios=stats, results=rows,
                sha256=hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    try:
        report = json.dumps(summarize(parser.parse_args().evidence), indent=2, allow_nan=False)
    except (OSError, ValueError, KeyError, TypeError, csv.Error):
        print("error: could not read a complete Windows FP16 capture", file=sys.stderr)
        raise SystemExit(1) from None
    print(report)
