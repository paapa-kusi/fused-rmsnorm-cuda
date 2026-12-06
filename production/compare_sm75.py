"""RTX 2070 (sm_75) FP16 in-place residual-add/RMSNorm comparator.

The plan and offline verification use only the stdlib. Only --check-runtime and
--run import torch and query CUDA.
"""
import argparse
import csv
import datetime
import hashlib
import importlib.util
from itertools import permutations
import json
import math
import os
import pathlib
import platform
import random
import shutil
import statistics
import re
import struct
import tempfile
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
REPO = ROOT.parent
PROTOCOL = "rmsnorm-sm75-fp16-inplace-v1"
DEVICE = {"name": "NVIDIA GeForce RTX 2070", "capability": [7, 5], "arch": "sm_75",
          "system": "Windows", "device_count": 1}
EPSILON = 1e-5
TOLERANCE = {"residual": "exact", "output_atol": 0.002, "output_rtol": 0.001,
             "reference": "finite FP64 normalization of the FP16 residual"}
CONTRACT = {
    "residual": "r <- fp16 round-to-nearest-even of x + r, before FP32 sum-of-squares",
    "sum_of_squares": "float32 accumulation of the rounded FP16 residual; mean over width",
    "output": "x <- y = r * rsqrt(mean + epsilon) * w evaluated in float32, "
              "final output rounded once to float16",
}
MODES = ("eager", "graph")
METHODS = ("torch_native", "custom_split", "custom_fused")
SEED, SLOTS, WARMUPS, ROUNDS = 207507, 16, 20, 30   # seed differs from archived 2027 and 73071
LEGACY_SCHEMA = "rmsnorm-sm75-fp16-run-v1"
SCHEMA = "rmsnorm-sm75-fp16-run-v2"
PROBE = {"x": 1.0, "r": 0.0, "w": 2.0}
ORIGINS = ("live-run", "synthetic-fixture")
PAIRS = (("custom_split", "custom_fused"), ("torch_native", "custom_fused"), ("torch_native", "custom_split"))
QUANTILES = (0.5, 0.9, 0.95)
MUTATIONS = ("omit_residual_rounding", "round_normalized_before_weight")
COMPILER_FLAGS = ["-O3", "-gencode=arch=compute_75,code=sm_75"]

_PRODUCT = lambda rows, widths: sorted([r, w] for r in rows for w in widths)
_EVIDENCE = "evidence/"


def _files(directory, names, sums):
    return [{"path": f"{_EVIDENCE}{directory}/{n}", "sha256": s} for n, s in zip(names, sums)]


# Embedded provenance: file hashes were copied from the committed capture manifest, from
# SHA256SUMS.txt of the archived CUB and dispatch-holdout runs, and (win-fp16) hashed locally.
KNOWN_MATRIX = {
    "rtx2070": [
        {"id": "fp32-rmsnorm-v1", "dtype": "float32", "columns": "rows,width,repeat,order,path,us_per_call",
         "shapes": _PRODUCT((1, 16, 256), (1, 255, 1024, 4097)), "in_repo": True,
         "csv": _files("rtx2070-2026-12-03", ("timings-1.csv", "timings-2.csv", "timings-3.csv"),
                       ("9a434050ea13311177f74b5d44dbaeffcd747c6ae89bb28a0b15715cb030a24e",
                        "0bf0ac45f381903b914e8aa97e49987fb60b1e91278707335f088cce3f0e96a7",
                        "42106cf85992386f51262d3b2789d9fed6591808da5e69e6c8141d938ac70cb6"))},
        {"id": "win-sm75-fp16-v1", "dtype": "float16", "columns": "rows,width,mode,round,order,path,us_per_call",
         "shapes": _PRODUCT((1, 16, 128), (255, 1024, 2048, 4096)), "in_repo": True,
         "csv": _files("rtx2070-win-fp16-2026-12-03", ("timings.csv", "timings-2.csv", "timings-3.csv"),
                       ("3b815ef995016f7f1334d4fc83a677190259161fe5f09850e7501a4f0427ff62",
                        "1344f504c5b89e9deb00622647af76acadb40835889022f54cecd9727b65f5bd",
                        "e5fbbd4cc4aee86aeef014f226aeda76e21f3556e4e31d9360499ad47aeefc41"))},
        {"id": "win-sm75-fp16-cub-v1", "dtype": "float16", "columns": "rows,width,mode,round,order,path,us_per_call",
         "shapes": _PRODUCT((1, 16, 128), (255, 1024, 2048, 4096)), "in_repo": False,
         "csv": _files("rtx2070-cub-fp16-2026-12-03", ("timings-1.csv", "timings-2.csv", "timings-3.csv"),
                       ("fda8a5356e5e94af450e13fcce71c63d1c8dea64055977c2301fa76213f48ddd",
                        "7e0ebed3149c005c64692640598fcd4b3acfae858fd7e66c032a6804567f6cf2",
                        "49744c1d02b029efec99a3c1bccc4e3f8780a91141068e913dac1841b5426dbb"))},
        {"id": "win-sm75-fp16-dispatch-holdout-v1", "dtype": "float16",
         "columns": "rows,width,mode,round,order,path,us_per_call",
         "shapes": _PRODUCT((2, 8, 24, 64), (1536, 3072, 4096)), "in_repo": False,
         "csv": _files("rtx2070-dispatch-holdout-2026-12-03", ("timings-1.csv", "timings-2.csv", "timings-3.csv"),
                       ("fd99a9ae77299618d8d38bf27270ec1c81a5f8ac176c9f1e47584d1c987726d8",
                        "2b6e9fb75a8a0fb47fa95af67921b5c9a031e58570ae78225743026352617030",
                        "0afa3e15fe9a0aa1d5913e2faa08cf2d79177e8e082f48eb12a5e7cdf5e02496"))},
    ],
    "l4": {"id": "rmsnorm-l4-fp16-inplace-v1", "measured": False,
           "note": "staged matrix from production/compare.py; no L4 result exists",
           "shapes": _PRODUCT((1, 16, 64, 256, 1024), (3584, 4096))},
}
for _entry in KNOWN_MATRIX["rtx2070"]:
    _entry["shape_set"] = {tuple(s) for s in _entry["shapes"]}


def shapes():
    """Three reproduction shapes and one shape fresh within FP16."""
    return ([{"rows": r, "width": 4096, "role": "archived-reproduction"} for r in (1, 16, 128)]
            + [{"rows": 7, "width": 4097, "role": "fresh-holdout"}])


def known_shapes():
    found = set()
    for entry in KNOWN_MATRIX["rtx2070"]:
        if entry["dtype"] == "float16":
            found |= entry["shape_set"]
    found |= {tuple(s) for s in KNOWN_MATRIX["l4"]["shapes"]}
    return found


def check_holdout(candidates):
    """Fail unless fresh shapes are absent from, and reproduction shapes present in, the known matrix."""
    known, fresh, reproduction = known_shapes(), [], []
    for item in candidates:
        key, label = (item["rows"], item["width"]), f"{item['rows']}x{item['width']}"
        if item["role"] == "fresh-holdout":
            if key in known:
                raise ValueError(f"fresh-holdout shape {label} is already in the known matrix")
            fresh.append(list(key))
        elif item["role"] == "archived-reproduction":
            if key not in known:
                raise ValueError(f"archived-reproduction shape {label} is not in the known matrix")
            reproduction.append(list(key))
        else:
            raise ValueError(f"unknown shape role: {item['role']}")
    return {"status": "passed", "fresh": fresh, "reproduction": reproduction,
            "known_shape_count": len(known),
            "known_sources": [e["id"] for e in KNOWN_MATRIX["rtx2070"] if e["dtype"] == "float16"]
            + [KNOWN_MATRIX["l4"]["id"]],
            "note": "Fresh within the FP16 matrix only. 7x4097 was already measured in FP32 crossover and warp runs."}


def _sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def verify_archive(root=REPO):
    """Check each embedded RTX 2070 CSV hash and shape set; absent archives are 'embedded-only'."""
    root, files = pathlib.Path(root), []
    for entry in KNOWN_MATRIX["rtx2070"]:
        for item in entry["csv"]:
            path = root / item["path"]
            row = {"path": item["path"], "dataset": entry["id"], "sha256": item["sha256"]}
            if not path.is_file():
                if entry["in_repo"]:
                    raise ValueError(f"required committed CSV is missing: {item['path']}")
                files.append({**row, "status": "embedded-only", "shapes_match": None})
                continue
            if _sha256(path) != item["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {item['path']}")
            with path.open(newline="") as stream:
                reader = csv.DictReader(stream)
                if ",".join(reader.fieldnames or []) != entry["columns"]:
                    raise ValueError(f"unexpected CSV header in {item['path']}")
                seen = {(int(r["rows"]), int(r["width"])) for r in reader}
            if seen != entry["shape_set"]:
                raise ValueError(f"shape set mismatch for {item['path']}")
            files.append({**row, "status": "verified", "shapes_match": True})
    return {"root": "repository checkout", "files": files}


# ---- numeric contract -------------------------------------------------------------------

def fp16(value):
    """Round a Python float to the nearest FP16 (ties to even) and return it as a float."""
    return struct.unpack("<e", struct.pack("<e", value))[0]


def reference(x, r, w, epsilon, mutation=None):
    """FP64 oracle for one row. `mutation` deliberately breaks the contract for tests only."""
    if mutation not in (None, *MUTATIONS):
        raise ValueError(f"unknown mutation: {mutation}")
    if not (len(x) == len(r) == len(w)) or not x:
        raise ValueError("x, r and w must be non-empty and equal length")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive and finite")
    xs, rs, ws = [fp16(v) for v in x], [fp16(v) for v in r], [fp16(v) for v in w]
    if not all(math.isfinite(v) for v in xs + rs + ws):
        raise ValueError("inputs must be finite in FP16")
    exact = [a + b for a, b in zip(xs, rs)]
    z = exact if mutation == "omit_residual_rounding" else [fp16(v) for v in exact]
    inv = 1.0 / math.sqrt(sum(v * v for v in z) / len(z) + epsilon)
    if mutation == "round_normalized_before_weight":
        out = [fp16(fp16(v * inv) * g) for v, g in zip(z, ws)]
    else:
        out = [fp16(v * inv * g) for v, g in zip(z, ws)]
    if not all(math.isfinite(v) for v in out):
        raise ValueError("reference normalization is not finite")
    return {"residual": tuple(fp16(v) if mutation != "omit_residual_rounding" else v for v in z),
            "output": tuple(out), "weights": tuple(ws), "unrounded": tuple(v * inv * g for v, g in zip(z, ws))}


def residual_matches(candidate, expected):
    return len(candidate) == len(expected) and all(a == b for a, b in zip(candidate, expected))


def output_within_tolerance(candidate, reference_values):
    """Finite candidates within atol + rtol*|reference| of the FP64 reference."""
    if len(candidate) != len(reference_values):
        raise ValueError("length mismatch")
    if not all(math.isfinite(v) for v in reference_values):
        raise ValueError("reference must be finite")
    return all(math.isfinite(c) and abs(c - ref) <= TOLERANCE["output_atol"] + TOLERANCE["output_rtol"] * abs(ref)
               for c, ref in zip(candidate, reference_values))


def synthetic_check():
    x, r, w = (0.5, 1.0, 2.0), (2.0 ** -10,) * 3, (0.3, 1.1, 1.7)
    good = reference(x, r, w, EPSILON)
    detected = [m for m in MUTATIONS if reference(x, r, w, EPSILON, m)["output"] != good["output"]]
    return {"label": "synthetic fixture, not a measurement", "width": 3, "x": list(x), "r": list(r),
            "weights_fp16": list(good["weights"]), "epsilon": EPSILON,
            "expected_residual": list(good["residual"]), "expected_output": list(good["output"]),
            "mutations_detected": detected}


# ---- timing design (dry; nothing here times anything) -----------------------------------

def percentile(values, q):
    """Nearest-rank percentile: the ceil(q*n)-th smallest value."""
    if not values:
        raise ValueError("no values")
    if not 0 < q <= 1:
        raise ValueError("q must be in (0, 1]")
    ordered = sorted(values)
    return ordered[max(1, math.ceil(q * len(ordered))) - 1]


def _shuffled_permutations(case, mode):
    perms = list(permutations(METHODS))
    random.Random(f"{SEED}:{case}:{mode}").shuffle(perms)
    return perms


def order(case, mode, round_index):
    """Balanced deterministic order: every one of the six permutations is used ROUNDS/6 times."""
    return list(_shuffled_permutations(case, mode)[round_index % 6])


def validate_records(records):
    methods = len(METHODS)
    per_group = ROUNDS * methods
    schedule = {(case, mode): _shuffled_permutations(case, mode)
                for case in range(len(shapes())) for mode in MODES}
    seen = {group: bytearray(per_group) for group in schedule}
    missing = per_group * len(seen)
    for record in records:
        case, mode, turn, pos, method = (record[k] for k in ("case", "mode", "round", "order", "method"))
        group = (case, mode)
        if (type(case) is not int or type(mode) is not str or group not in seen
                or type(turn) is not int or not 0 <= turn < ROUNDS
                or type(pos) is not int or not 0 <= pos < methods
                or method != schedule[group][turn % 6][pos]):
            raise ValueError(f"Unexpected sample: {(case, mode, turn, pos, method)}")
        slot = turn * methods + pos
        if seen[group][slot]:
            raise ValueError(f"Repeated sample: {(case, mode, turn, pos, method)}")
        seen[group][slot] = 1
        missing -= 1
        value = record["us_per_call"]
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError("Latency must be a positive finite number")
    if missing:
        raise ValueError(f"Missing {missing} required samples")


def summarize(records):
    groups = {}
    for row in records:
        groups.setdefault((row["case"], row["mode"], row["method"]), []).append(row["us_per_call"])
    return [{"case": c, "mode": mode, "method": m, "samples": len(v), "median_us": statistics.median(v),
             **{f"p{round(q * 100)}_us": percentile(v, q) for q in QUANTILES}}
            for (c, mode, m), v in sorted(groups.items())]


# ---- runtime guards ---------------------------------------------------------------------

class GuardError(ValueError):
    """A fail-closed runtime guard refusal; the message is the exact CLI diagnostic."""


class ParityError(ValueError):
    """An arm/mode disagreed with the independent FP64 reference; no timing may follow."""


def validate_runtime(facts):
    if facts.get("system") != DEVICE["system"]:
        raise GuardError(f"Expected {DEVICE['system']}; got {facts.get('system')}.")
    cuda = facts.get("torch_cuda")
    if cuda is None:
        raise GuardError("PyTorch has no CUDA build (torch.version.cuda is None).")
    if not isinstance(cuda, str) or not cuda.strip():
        raise GuardError("torch.version.cuda is blank or not a string.")
    if facts.get("cuda_available") is not True:
        raise GuardError("torch.cuda.is_available() is False.")
    count = facts.get("device_count")
    if type(count) is not int or count != 1:
        raise GuardError(f"Expected exactly one visible CUDA device; got {count}.")
    if facts.get("name") != DEVICE["name"]:
        raise GuardError(f"Expected {DEVICE['name']}; got {facts.get('name')}.")
    capability = facts.get("capability")
    if (not isinstance(capability, (list, tuple))
            or not _matches_receipt_value(list(capability), DEVICE["capability"])):
        known = isinstance(capability, (list, tuple)) and capability
        got = ".".join(str(v) for v in capability) if known else "unknown"
        raise GuardError("Expected compute capability 7.5 (sm_75); got " + got + ".")
    if facts.get("rms_norm_callable") is not True:
        raise GuardError("torch.nn.functional.rms_norm is missing or not callable.")
    return dict(facts)


def _run(args):
    return subprocess.run(args, text=True, capture_output=True, check=True, timeout=15).stdout


def check_toolchain(tc, run=_run):
    """Discover the nvcc that torch.utils.cpp_extension would use; never compiles or loads anything."""
    home, override = tc.get("cuda_home"), tc.get("pytorch_nvcc")
    if override:
        if not pathlib.Path(override).is_file():
            raise GuardError("PYTORCH_NVCC must be a plain executable path; wrappers or commands with "
                             f"arguments are unsupported: {override}")
        nvcc, selected_by = pathlib.Path(override), "PYTORCH_NVCC"
    else:
        if not home:
            raise GuardError("torch.utils.cpp_extension.CUDA_HOME is unset; nvcc cannot be selected.")
        found = [p for p in (pathlib.Path(home) / "bin" / n for n in ("nvcc.exe", "nvcc")) if p.is_file()]
        nvcc, selected_by = (found[0] if found else pathlib.Path(home) / "bin" / "nvcc.exe"), "CUDA_HOME"
    if not nvcc.is_file() or not os.access(nvcc, os.X_OK):
        raise GuardError(f"Selected nvcc is missing or not executable: {nvcc}")
    if not tc.get("cl"):
        raise GuardError("cl.exe was not found on PATH; start from an x64 Native Tools prompt.")
    if not tc.get("ninja"):
        raise GuardError("ninja was not found on PATH.")
    try:
        version, codes = run([str(nvcc), "--version"]), run([str(nvcc), "--list-gpu-code"])
    except (OSError, subprocess.SubprocessError) as error:
        raise GuardError(f"Running {nvcc} failed: {error}")
    seen = re.search(r"release (\d+)\.(\d+)", version)
    wanted = re.match(r"\s*(\d+)\.(\d+)", str(tc.get("torch_cuda") or ""))
    if not seen:
        raise GuardError("Could not read the CUDA release from nvcc --version.")
    warnings = []
    if wanted and seen.group(1) != wanted.group(1):
        raise GuardError(f"Selected nvcc CUDA {seen.group(1)} does not match torch.version.cuda "
                         f"{tc.get('torch_cuda')} (major mismatch).")
    if wanted and seen.group(2) != wanted.group(2):
        warnings.append(f"nvcc CUDA {seen.group(1)}.{seen.group(2)} differs from "
                        f"torch.version.cuda {tc.get('torch_cuda')} (minor only); "
                        "no matching policy is established for this protocol.")
    if "sm_75" not in codes.split():
        raise GuardError("Selected nvcc cannot target sm_75.")
    return {"cuda_home": home, "nvcc_path": str(nvcc), "selected_by": selected_by,
            "nvcc_version": version.strip(), "sm_75": True, "cl": tc["cl"], "ninja": tc["ninja"],
            "warnings": warnings,
            "unverified": "compile/load, host compiler compatibility and tensor execution unverified"}


def live_facts():
    """The only code path that imports torch and queries CUDA; used by --check-runtime."""
    try:
        import torch
    except ImportError:
        raise GuardError("PyTorch is not importable; the sm_75 live guard cannot run and there is no fallback.")
    if platform.system() != DEVICE["system"]:  # refuse before any CUDA query on the wrong OS
        return {"system": platform.system(), "torch": torch.__version__, "torch_cuda": torch.version.cuda}
    available = bool(torch.cuda.is_available())
    facts = {"system": platform.system(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
             "cuda_available": available, "device_count": torch.cuda.device_count() if available else 0,
             "rms_norm_callable": callable(getattr(torch.nn.functional, "rms_norm", None))}
    if available and facts["device_count"] == 1:
        facts["name"] = torch.cuda.get_device_name(0)
        facts["capability"] = list(torch.cuda.get_device_capability(0))
    return facts


def live_toolchain(torch_cuda):
    """Import-only discovery (CUDA_HOME, env, PATH); no CUDA call."""
    from torch.utils.cpp_extension import CUDA_HOME
    return {"cuda_home": CUDA_HOME, "pytorch_nvcc": os.environ.get("PYTORCH_NVCC"), "torch_cuda": torch_cuda,
            "cl": shutil.which("cl"), "ninja": shutil.which("ninja")}


def inventory():
    """No-hardware inventory: reports what could be found without importing torch or calling CUDA."""
    return {"cuda_calls": False, "torch_imported": sys.modules.get("torch") is not None,
            "torch_installed": importlib.util.find_spec("torch") is not None,
            "nvcc_on_path": shutil.which("nvcc"), "system": platform.system(), "machine": platform.machine(),
            "python": platform.python_version(),
            "note": "Presence checks only; this is not a runtime guard and proves nothing about the GPU. "
                    "Use --check-runtime on the RTX 2070 host for the live guard."}


# ---- plan -------------------------------------------------------------------------------

def _staged():
    py = r"py -3 -B production\compare_sm75.py"
    return {
        "print_plan": {"implemented": True, "touches_cuda": False, "windows": f"{py} --print-plan"},
        "check_holdout": {"implemented": True, "touches_cuda": False, "windows": f"{py} --check-holdout"},
        "inventory": {"implemented": True, "touches_cuda": False, "windows": f"{py} --inventory"},
        "check_runtime": {"implemented": True, "touches_cuda": True,
                          "windows": f"{py} --check-runtime",
                          "note": "future live guard; imports torch, queries the device and discovers nvcc/cl/ninja; no compile or "
                                  "tensor execution; not run in P0"},
        "tests": {"implemented": True, "touches_cuda": False,
                  "windows": r"py -3 -B -m unittest discover -s tests -v"},
        "run": {"implemented": True, "touches_cuda": True, "windows": f"{py} --run --output <new file>.json",
                "note": "never run by the test suite. Needs the RTX 2070 Windows host; builds production/kernel.cu "
                        "after the device and toolchain gates, checks parity for every arm and mode before any "
                        "timing, writes one complete receipt or nothing. Exit 2 gate, 4 parity, 5 build/runtime."},
        "verify_report": {"implemented": True, "touches_cuda": False,
                          "windows": f"{py} --verify-report <receipt>.json"},
    }


def seed_cases():
    return [{"case": index, "torch_cpu_seed": SEED + index, **shape}
            for index, shape in enumerate(shapes())]


def seed_manifest():
    return {
        "id": "sm75-fp16-seeds-v1",
        "cases": seed_cases(),
        "scope": {"fresh_holdout_dtype": "float16", "known_fp32_pairs": [[7, 4097]]},
        "recipe": {
            "generator": "one torch CPU Generator per case, manually seeded with torch_cpu_seed",
            "draw_dtype": "float32",
            "draw_order": ["x: randn(rows,width), cast to FP16",
                           "r: randn(rows,width), cast to FP16",
                           "w: 1 + 0.15 * randn(width), cast to FP16"],
            "cancellation": "after casting, set r[0,0] = -x[0,0]",
            "content_sha256": "per tensor, C-order IEEE 754 binary16 little-endian bytes, after cancellation",
        },
        "arm_order": {"seed_template": f"{SEED}:{{case}}:{{mode}}", "rng": "Python random.Random",
                      "recipe": "shuffle the six permutations for each case and mode; cycle by round"},
        "archive_seed_provenance": {
            "historical_fp32_and_windows_fp16_reported_seed": 2027,
            "historical_fp16_other_archived_seed": 73071,
            "fp32_reported_process_seeds": {"crossover": [2027, 2028, 2029],
                                            "dispatch_holdout": [2141, 2142, 2143],
                                            "warp": [2211, 2212, 2213]},
            "fp32_warp_retained_script_seed": 2027,
            "fp32_warp_invoked_seed_substitution": None,
        },
    }


def fp16_digest(values):
    digest = hashlib.sha256()
    for value in values:
        digest.update(struct.pack("<e", value))
    return digest.hexdigest()


SOURCE_FILES = ("compare_sm75.py", "kernel.cu")


def source_hashes():
    return {name: _sha256(ROOT / name) for name in SOURCE_FILES}


def plan():
    return {
        "protocol": PROTOCOL,
        "measurement_status": "dry run: no measurements, no GPU, no torch",
        "required_device": DEVICE,
        "dtype": "float16",
        "tensors": {"x": "independent contiguous float16", "r": "independent contiguous float16",
                    "w": "contiguous float16 weight"},
        "mutations": ["r", "x"],
        "epsilon": EPSILON,
        "contract": dict(CONTRACT),
        "tolerance": TOLERANCE,
        "synthetic_check": synthetic_check(),
        "methods": list(METHODS),
        "native_baseline": {
            "name": "torch_native",
            "statements": ["r.add_(x)",
                           "x.copy_(torch.nn.functional.rms_norm(r, (x.shape[-1],), weight=w, eps=eps))"],
            "copy_in_timed_region": True,
            "fused_dispatch_claim": "unverified: requires a dispatch trace on the installed runtime",
        },
        "paired_controls": ["custom_split", "custom_fused"],
        "cub": {"historical": {"status": "archived separate-process evidence, not paired with this run",
                               "dataset": "win-sm75-fp16-cub-v1"},
                "future_control": "fresh same-process CUB control: not implemented"},
        "historical_failed_gate": {"floor": 0.95, "dataset": "win-sm75-fp16-dispatch-holdout-v1",
                                   "outcome": "failed in both modes; dispatch policy not promoted"},
        "matrix": shapes(),
        "seed_manifest": seed_manifest(),
        "graph_probe": PROBE,
        "holdout_check": check_holdout(shapes()),
        "compiler_flags": COMPILER_FLAGS,
        "timing": {
            "performed_in_p0": False,
            "seed": SEED,
            "seed_note": "inputs drawn per case from seed + case; differs from archived seeds 2027 and 73071",
            "warmups_per_method_mode": WARMUPS,
            "rounds": ROUNDS,
            "calls_per_sample": SLOTS,
            "calls_note": "one independent x/r buffer pair per call slot; inputs reset and device synchronized "
                          "before the start event",
            "events": "torch.cuda.Event(enable_timing=True) start/end on the current stream; end.synchronize() "
                      "before reading elapsed_time",
            "synchronization": "torch.cuda.synchronize() after every reset and warmup",
            "timed_region": "kernel launches (or one graph replay) including the final x.copy_; "
                            "excludes resets, graph capture, parity and harness allocations/setup; "
                            "allocations intrinsic to the native PyTorch operator (e.g. rms_norm output "
                            "temporaries) are part of the timed path",
            "ordering": "per (case, mode) a seeded shuffle of all six method permutations, cycled across rounds so "
                        "each runs rounds/6 times",
            "quantiles": {"definition": "nearest-rank", "reported": list(QUANTILES)},
            "modes": list(MODES),
            "warmup_scope": "Eager parity precedes side-stream capture setup warmups. Setup runs before parity "
                            "for graph replay. Protocol warmups and timing run after all parity and replay probes.",
            "graph_policy": "Eager and graph samples are never pooled. Capture uses an explicit side stream "
                            "with caller-to-side and side-to-caller waits. Seeded and changed-input graph replay "
                            "read back both outputs before timing. Changed outputs must match the rounded FP16 "
                            "reference exactly.",
        },
        "staged_commands": _staged(),
        "source_sha256": source_hashes(),
    }


# ---- execution boundary -------------------------------------------------------------------

def reference_matrix(x_rows, r_rows, w, epsilon):
    rows = [reference(x, r, w, epsilon) for x, r in zip(x_rows, r_rows)]
    return {"residual": [row["residual"] for row in rows], "unrounded": [row["unrounded"] for row in rows]}


def check_parity(out_r, out_x, ref, *, case, method, mode, slots, slots_identical):
    """Exact residual and finite in-tolerance output versus the independent FP64 reference."""
    label = f"case {case} {method} {mode}"
    if not slots_identical:
        raise ParityError(f"{label}: slots differ")
    if len(out_r) != len(ref["residual"]) or len(out_x) != len(ref["unrounded"]) or any(
            len(a) != len(b) for a, b in zip(out_r, ref["residual"])) or any(
            len(a) != len(b) for a, b in zip(out_x, ref["unrounded"])):
        raise ParityError(f"{label}: output shape mismatch")
    max_abs = fraction = 0.0
    for i, (rr, rx, er, ey) in enumerate(zip(out_r, out_x, ref["residual"], ref["unrounded"])):
        for j, (a, b, c, d) in enumerate(zip(rr, rx, er, ey)):
            if a != c:
                raise ParityError(f"{label}: residual mismatch at ({i}, {j}): got {a}, expected {c}")
            if not math.isfinite(b):
                raise ParityError(f"{label}: non-finite output at ({i}, {j})")
            error, bound = abs(b - d), TOLERANCE["output_atol"] + TOLERANCE["output_rtol"] * abs(d)
            if error > bound:
                raise ParityError(f"{label}: output error {error} exceeds {bound} at ({i}, {j})")
            max_abs, fraction = max(max_abs, error), max(fraction, error / bound)
    return {"case": case, "method": method, "mode": mode, "slots_checked": slots, "slots_identical": True,
            "residual_exact": True, "finite": True, "max_abs_error": max_abs, "max_tolerance_fraction": fraction}


def run_protocol(states):
    """All parity (every case, arm, mode) first; only then warmup and timing. Aborts on any failure."""
    parity = [state.verify(method, "eager") for state in states for method in METHODS]
    probes = []
    for state in states:
        state.capture()
        parity.extend(state.verify(method, "graph") for method in METHODS)
        probes.extend(state.verify_probe(method) for method in METHODS)
    validate_parity_records(parity, MODES)
    validate_parity_records(probes, ("graph",), exact_output=True)
    records = []
    for case, state in enumerate(states):
        for mode in MODES:
            for method in METHODS:
                state.warmup(method, mode)
            schedule = _shuffled_permutations(case, mode)
            for rd in range(ROUNDS):
                for pos, method in enumerate(schedule[rd % 6]):
                    records.append({"case": case, "mode": mode, "round": rd, "order": pos, "method": method,
                                    "us_per_call": state.sample(method, mode), "sequence": len(records)})
    validate_records(records)
    return parity, probes, records


def paired_ratios(records):
    by = {}
    for item in records:
        by.setdefault((item["case"], item["mode"], item["round"]), {})[item["method"]] = item["us_per_call"]
    rows = []
    for case, mode in sorted({(c, m) for c, m, _ in by}):
        for num, den in PAIRS:
            ratios = [by[(case, mode, rd)][num] / by[(case, mode, rd)][den] for rd in range(ROUNDS)]
            rows.append({"case": case, "mode": mode, "numerator": num, "denominator": den, "rounds": len(ratios),
                         "median_numerator_over_denominator": statistics.median(ratios),
                         "rounds_denominator_faster": sum(v > 1 for v in ratios)})
    return rows


def seal(report):
    body = {k: v for k, v in report.items() if k != "receipt_sha256"}
    text = json.dumps(body, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_report(*, hardware, parity, probes, records, inputs, invocation, origin, frozen_plan=None):
    frozen_plan = plan() if frozen_plan is None else frozen_plan
    report = {"schema": SCHEMA, "protocol": PROTOCOL, "origin": origin, "status": "completed",
              "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "plan": frozen_plan, "hardware": hardware,
              "sources": frozen_plan["source_sha256"], "invocation": invocation, "inputs": inputs,
              "parity": parity, "graph_probe": probes, "records": records,
              "summary": summarize(records), "paired": paired_ratios(records),
              "limitations": ["One process, one GPU, one host; samples are 16-call event batches, not requests.",
                              "Native baseline dispatch (fused or composed) was not traced; its time describes "
                              "whatever torch executed, including operator-internal allocations.",
                              "Toolchain discovery does not prove host compiler compatibility beyond this build.",
                              "Clock observations are snapshots; no clock locking, hardware counters or end-to-end claims.",
                              "Historical CUB comparison and its failed 0.95 floor are archived, not part of this run."]}
    report["receipt_sha256"] = seal(report)
    return report


def validate_parity_records(rows, modes, *, exact_output=False):
    expected = {(c, m, mode) for c in range(len(shapes())) for m in METHODS for mode in modes}
    seen = set()
    for row in rows:
        key = (row["case"], row["method"], row["mode"])
        fraction, error = row["max_tolerance_fraction"], row["max_abs_error"]
        if (type(row["case"]) is not int or type(row["slots_checked"]) is not int
                or type(row["mode"]) is not str or type(row["method"]) is not str
                or type(fraction) not in (int, float) or type(error) not in (int, float)
                or key in seen or key not in expected or row["residual_exact"] is not True or row["finite"] is not True
                or row["slots_identical"] is not True or row["slots_checked"] != SLOTS
                or not math.isfinite(fraction) or not 0 <= fraction <= 1
                or not math.isfinite(error) or error < 0
                or (exact_output and (error != 0 or fraction != 0))):
            raise ValueError(f"invalid parity record: {key}")
        seen.add(key)
    if seen != expected:
        raise ValueError("parity records do not cover every case, arm and mode")


def _matches_receipt_value(actual, expected, *, numeric_fields=()):
    """Match JSON types exactly, except that selected numeric fields accept both int and float."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _matches_receipt_value(actual[key], value, numeric_fields=numeric_fields)
            or (key in numeric_fields and type(actual[key]) in (int, float)
                and type(value) in (int, float) and actual[key] == value)
            for key, value in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _matches_receipt_value(item, value, numeric_fields=numeric_fields) for item, value in zip(actual, expected))
    return actual == expected


def validate_input_digests(inputs):
    for entry, expected in zip(inputs, seed_cases(), strict=True):
        if not _matches_receipt_value({key: entry[key] for key in expected}, expected):
            raise ValueError("receipt input cases differ from the seed manifest")
        digests = entry["sha256"]
        if digests.keys() != {"x", "r", "w"} or not all(
                isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) for value in digests.values()):
            raise ValueError("invalid input content digests")


def verify_report(report):
    """Recompute everything derivable from the raw records; integrity only, not proof of origin."""
    if not isinstance(report, dict) or report.get("receipt_sha256") != seal(report):
        raise ValueError("receipt checksum mismatch")
    if report.get("schema") not in (LEGACY_SCHEMA, SCHEMA) or report.get("status") != "completed":
        raise ValueError("receipt is not a completed supported SM75 report")
    if report.get("origin") not in ORIGINS:
        raise ValueError(f"unknown receipt origin: {report.get('origin')}")
    claimed = report.get("plan")
    if not isinstance(claimed, dict) or not isinstance(claimed.get("timing"), dict):
        raise ValueError("receipt plan and timing must be objects")
    timing = claimed["timing"]
    frozen_fields = {"protocol": PROTOCOL, "matrix": shapes(), "methods": list(METHODS),
                     "epsilon": EPSILON, "required_device": DEVICE, "tolerance": TOLERANCE}
    frozen_timing = {"modes": list(MODES), "seed": SEED, "rounds": ROUNDS,
                     "calls_per_sample": SLOTS, "warmups_per_method_mode": WARMUPS}
    if (report.get("protocol") != PROTOCOL
            or not _matches_receipt_value({key: claimed.get(key) for key in frozen_fields}, frozen_fields)
            or not _matches_receipt_value({key: timing.get(key) for key in frozen_timing}, frozen_timing)):
        raise ValueError("receipt plan does not match the reviewed protocol")
    validate_runtime(report["hardware"]["facts"])
    validate_records(report["records"])
    latency_fields = {"median_us", *(f"p{round(q * 100)}_us" for q in QUANTILES)}
    if not _matches_receipt_value(report["summary"], summarize(report["records"]), numeric_fields=latency_fields):
        raise ValueError("summary does not match raw records")
    if not _matches_receipt_value(report["paired"], paired_ratios(report["records"]),
                                  numeric_fields=("median_numerator_over_denominator",)):
        raise ValueError("paired ratios do not match raw records")
    validate_parity_records(report["parity"], MODES)
    probes = 0
    if report["schema"] == SCHEMA:
        if (not _matches_receipt_value(claimed.get("seed_manifest"), seed_manifest())
                or not _matches_receipt_value(claimed.get("graph_probe"), PROBE)):
            raise ValueError("receipt seed manifest or graph probe differs from the frozen plan")
        if claimed.get("contract") != CONTRACT:
            raise ValueError("receipt numerical contract differs from the frozen plan")
        sources = report["sources"]
        if sources != claimed["source_sha256"]:
            raise ValueError("receipt source hashes differ from the frozen plan")
        if (not isinstance(sources, dict) or sources.keys() != set(SOURCE_FILES)
                or any(not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                       for digest in sources.values())):
            raise ValueError("invalid receipt sources or digests")
        for sequence, row in enumerate(report["records"]):
            group = row["case"] * len(MODES) + MODES.index(row["mode"])
            slot = (group * ROUNDS + row["round"]) * len(METHODS) + row["order"]
            if type(row.get("sequence")) is not int or row["sequence"] != sequence or sequence != slot:
                raise ValueError("invalid receipt sequence")
        validate_input_digests(report["inputs"])
        invocation = report["invocation"]
        if (not isinstance(invocation["cwd"], str) or not invocation["cwd"]
                or not isinstance(invocation["argv"], list) or not invocation["argv"]
                or not all(isinstance(arg, str) for arg in invocation["argv"])):
            raise ValueError("invalid invocation provenance")
        validate_parity_records(report["graph_probe"], ("graph",), exact_output=True)
        probes = len(report["graph_probe"])
    current = source_hashes()
    return {"claimed_origin": report["origin"], "synthetic": report["origin"] == "synthetic-fixture",
            "origin_verified": False, "hardware_evidence": False,
            "records": len(report["records"]), "parity_records": len(report["parity"]),
            "graph_probe_records": probes,
            "sources_match_current_checkout": report["sources"] == current,
            "note": "integrity and internal consistency only; the seal does not authenticate who produced the "
                    "receipt or that it came from the stated hardware, so origin_verified and "
                    "hardware_evidence are always false offline"}


def write_report_exclusive(path, report):
    """Serialize first; stage in a uniquely named same-directory temp we own; publish without overwriting."""
    path = pathlib.Path(path)
    text = json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n"
    if path.exists():
        raise ValueError("refusing to overwrite an existing report")
    descriptor, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".partial", dir=path.parent)
    staged = pathlib.Path(name)  # created by us (O_EXCL); only this file is ever removed
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
        try:
            os.link(staged, path)
        except FileExistsError:
            raise ValueError("refusing to overwrite an existing report")
    finally:
        staged.unlink(missing_ok=True)


def native_baseline(torch):
    def run(x, r, w, eps):
        r.add_(x)
        x.copy_(torch.nn.functional.rms_norm(r, (x.shape[-1],), weight=w, eps=eps))
    return run


class TorchCase:
    """One shape's static buffers, eager rings and captured graphs. Only constructed by --run."""

    def __init__(self, torch, ext, index, shape):
        self.torch, self.index = torch, index
        rows, width = shape["rows"], shape["width"]
        seed_case = seed_cases()[index]
        gen = torch.Generator(device="cpu").manual_seed(seed_case["torch_cpu_seed"])
        draw = {"generator": gen, "dtype": torch.float32, "device": "cpu"}
        x = torch.randn((rows, width), **draw).half()
        r = torch.randn((rows, width), **draw).half()
        w = (1 + 0.15 * torch.randn((width,), **draw)).half()
        r[0, 0] = -x[0, 0]
        x_rows, r_rows, weight = x.tolist(), r.tolist(), w.tolist()
        self.inputs = {**seed_case, "sha256": {
            "x": fp16_digest(v for row in x_rows for v in row),
            "r": fp16_digest(v for row in r_rows for v in row),
            "w": fp16_digest(weight),
        }}
        self.ref = reference_matrix(x_rows, r_rows, weight, EPSILON)
        probe_residual = fp16(PROBE["x"] + PROBE["r"])
        probe_output = fp16(probe_residual * PROBE["w"] / math.sqrt(probe_residual ** 2 + EPSILON))
        self.probe_ref = {"residual": [[probe_residual] * width] * rows,
                          "unrounded": [[probe_output] * width] * rows}
        self.x_src, self.r_src, self.w_src = x.to("cuda"), r.to("cuda"), w.to("cuda")
        self.w = self.w_src.clone()
        self.xw = torch.empty((SLOTS, rows, width), dtype=torch.float16, device="cuda")
        self.rw = torch.empty_like(self.xw)
        self.xs, self.rs = self.xw.unbind(0), self.rw.unbind(0)
        self.begin, self.end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        self.fns = {"torch_native": native_baseline(torch),
                    "custom_split": lambda a, b, g, e: ext.run(a, b, g, e, False),
                    "custom_fused": lambda a, b, g, e: ext.run(a, b, g, e, True)}
        self.graphs = {}

    def capture(self):
        cuda = self.torch.cuda
        caller = cuda.current_stream()
        self.capture_stream = cuda.Stream()
        self.capture_stream.wait_stream(caller)
        with cuda.stream(self.capture_stream):
            for fn in self.fns.values():
                for _ in range(WARMUPS):
                    self._copy_inputs()
                    self._ring(fn)
        caller.wait_stream(self.capture_stream)
        with cuda.stream(self.capture_stream):
            for method, fn in self.fns.items():
                self._copy_inputs()
                graph = cuda.CUDAGraph()
                with cuda.graph(graph, stream=self.capture_stream):
                    self._ring(fn)
                self.graphs[method] = graph
        caller.wait_stream(self.capture_stream)

    def _copy_inputs(self):
        self.xw.copy_(self.x_src.expand_as(self.xw))
        self.rw.copy_(self.r_src.expand_as(self.rw))

    def _reset(self):
        self._copy_inputs()
        self.torch.cuda.synchronize()

    def _ring(self, fn):
        for slot in range(SLOTS):
            fn(self.xs[slot], self.rs[slot], self.w, EPSILON)

    def _launch(self, method, mode):
        if mode == "eager":
            self._ring(self.fns[method])
        else:
            self.graphs[method].replay()

    def verify(self, method, mode):
        self._reset()
        self._launch(method, mode)
        return self._read_parity(method, mode, self.ref)

    def verify_probe(self, method):
        try:
            self.xw.fill_(PROBE["x"])
            self.rw.fill_(PROBE["r"])
            self.w.fill_(PROBE["w"])
            self._launch(method, "graph")
            record = self._read_parity(method, "graph", self.probe_ref)
            if record["max_abs_error"] != 0:
                raise ParityError(f"case {self.index} {method} graph probe: output error versus rounded FP16")
            return record
        finally:
            self.w.copy_(self.w_src)
            self._reset()

    def _read_parity(self, method, mode, ref):
        self.torch.cuda.synchronize()
        same = bool((self.xw == self.xw[0]).all().item() and (self.rw == self.rw[0]).all().item())
        return check_parity(self.rw[0].cpu().tolist(), self.xw[0].cpu().tolist(), ref, case=self.index,
                            method=method, mode=mode, slots=SLOTS, slots_identical=same)

    def warmup(self, method, mode):
        for _ in range(WARMUPS):
            self._reset()
            self._launch(method, mode)
            self.torch.cuda.synchronize()

    def sample(self, method, mode):
        self._reset()  # outside the timed region; ends synchronized
        self.begin.record()
        self._launch(method, mode)
        self.end.record()
        self.end.synchronize()
        return self.begin.elapsed_time(self.end) * 1000 / SLOTS


def load_extension(torch, build_dir):
    from torch.utils.cpp_extension import load
    os.environ["TORCH_CUDA_ARCH_LIST"] = "7.5"
    build_dir.mkdir()
    name = "portfolio_residual_rms_sm75_" + _sha256(ROOT / "kernel.cu")[:12]
    return load(name=name, sources=[str(ROOT / "kernel.cu")], extra_cuda_cflags=COMPILER_FLAGS,
                build_directory=str(build_dir), verbose=False)


def driver_version():
    try:
        return _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]).strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def clock_observation():
    fields = ("clocks.current.graphics", "clocks.current.sm", "clocks.current.memory", "temperature.gpu", "pstate")
    values = [None] * len(fields)
    timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    try:
        raw = _run(["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"])
        lines = list(csv.reader(raw.splitlines(), skipinitialspace=True))
        if len(lines) == 1 and len(lines[0]) == len(fields):
            values = [v.strip() if re.fullmatch(r"(?:[0-9]+|P[0-9]+)", v.strip()) else None for v in lines[0]]
    except (OSError, subprocess.SubprocessError):
        pass
    return {"utc": timestamp, **dict(zip(fields, values))}


def run_live(output):
    """The only path that builds the extension and executes CUDA work. Gates first; one receipt or nothing."""
    output = pathlib.Path(output)
    build_dir = output.with_name(output.name + ".build")
    if output.exists() or build_dir.exists():
        raise GuardError("refusing to overwrite an existing report or build directory")
    facts = validate_runtime(live_facts())
    toolchain = check_toolchain(live_toolchain(facts["torch_cuda"]))
    import torch
    frozen_plan = plan()
    invocation = {"cwd": os.getcwd(), "argv": list(sys.orig_argv)}
    ext = load_extension(torch, build_dir)
    with torch.inference_mode():
        states = [TorchCase(torch, ext, i, shape) for i, shape in enumerate(shapes())]
        inputs = [state.inputs for state in states]
        validate_input_digests(inputs)
        before = clock_observation()
        parity, probes, records = run_protocol(states)
        after = clock_observation()
    if frozen_plan["source_sha256"] != source_hashes():
        raise GuardError("sources changed during the benchmark")
    try:
        uuid = str(torch.cuda.get_device_properties(0).uuid)
    except Exception:  # property absent on older torch; never blocks a run
        uuid = None
    module_file = pathlib.Path(getattr(ext, "__file__", "") or "")
    hardware = {"facts": facts, "toolchain": toolchain, "driver_version": driver_version(),
                "gpu_uuid": uuid, "clock_observations": {"before_protocol": before, "after_protocol": after},
                "extension_binary_sha256": _sha256(module_file) if module_file.is_file() else None,
                "python": platform.python_version(), "platform": platform.platform(),
                "torch_git_version": getattr(torch.version, "git_version", None),
                "torch_cuda_arch_list": "7.5", "extension_build_dir": str(build_dir)}
    report = build_report(hardware=hardware, parity=parity, probes=probes, records=records,
                          inputs=inputs, invocation=invocation, origin="live-run", frozen_plan=frozen_plan)
    verify_report(report)
    write_report_exclusive(output, report)
    return report


# ---- CLI --------------------------------------------------------------------------------

def _fail(code, message):
    print(f"error: {message}", file=sys.stderr)
    return code


def _unique_json_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate receipt JSON key: {key!r}")
        obj[key] = value
    return obj


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    for flag in ("print-plan", "check-holdout", "inventory", "check-runtime", "run"):
        group.add_argument("--" + flag, action="store_true")
    group.add_argument("--verify-report", type=pathlib.Path, metavar="RECEIPT")
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument("--fixture-facts", type=pathlib.Path,
                        help="with --check-runtime: JSON facts for guard testing; not hardware evidence")
    args = parser.parse_args(argv)
    if args.output and not args.run:
        parser.error("--output is only valid with --run")
    if args.output and args.output.exists():
        parser.error("refusing to overwrite an existing report")
    if args.output and args.output.with_name(args.output.name + ".build").exists():
        parser.error("refusing to overwrite an existing build directory")
    if args.fixture_facts and not args.check_runtime:
        parser.error("--fixture-facts is only valid with --check-runtime")
    if args.run and not args.output:
        parser.error("--run requires --output")
    if args.verify_report:
        try:
            report = json.loads(args.verify_report.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_object)
            result = verify_report(report)
        except RecursionError:
            return _fail(2, f"cannot verify {args.verify_report}: receipt JSON is nested too deeply")
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, AttributeError, OverflowError) as error:
            return _fail(2, f"cannot verify {args.verify_report}: {type(error).__name__}")
        except ValueError as error:
            return _fail(2, str(error))
        print(json.dumps(result, indent=2))
        return 0
    if args.run:
        try:
            report = run_live(args.output)
        except GuardError as error:
            return _fail(2, str(error))
        except ParityError as error:
            return _fail(4, f"parity failed, no receipt written: {error}")
        except Exception as error:  # build or CUDA failure: no fallback, no partial receipt
            return _fail(5, f"benchmark failed, no receipt written: {type(error).__name__}: {error}")
        print(json.dumps({"status": "completed", "output": str(args.output),
                          "receipt_sha256": report["receipt_sha256"]}, indent=2))
        return 0
    try:
        if args.check_runtime:
            if args.fixture_facts:
                try:
                    facts = json.loads(args.fixture_facts.read_text(encoding="utf-8"))
                except (OSError, UnicodeDecodeError) as error:
                    return _fail(2, f"--fixture-facts cannot be read: {getattr(error, 'strerror', None) or error}")
                except json.JSONDecodeError as error:
                    return _fail(2, f"--fixture-facts is not valid JSON: {error}")
                if not isinstance(facts, dict):
                    return _fail(2, "--fixture-facts must contain a JSON object")
                report = {"source": "fixture-facts: not hardware evidence", "facts": validate_runtime(facts),
                          "verdict": "synthetic fixture facts, not hardware evidence; device metadata guard only; "
                                     "toolchain, extension build and tensor execution unverified"}
            else:
                facts = validate_runtime(live_facts())
                report = {"source": "live torch query", "facts": facts,
                          "toolchain": check_toolchain(live_toolchain(facts["torch_cuda"])),
                          "verdict": "device metadata and toolchain discovery checked; compile/load, host compiler "
                                     "compatibility and tensor execution unverified"}
        elif args.check_holdout:
            report = {**check_holdout(shapes()), "provenance": verify_archive()}
        elif args.inventory:
            report = inventory()
        else:
            report = plan()
    except GuardError as error:
        return _fail(2, str(error))
    except ValueError as error:
        return _fail(2, str(error))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
