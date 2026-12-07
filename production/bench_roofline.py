"""Plan or run the SM75 FP16 RMSNorm comparison and optional Nsight Compute pass."""

import argparse
import builtins
import csv
import ctypes
import datetime
import functools
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import traceback

ROOT = Path(__file__).resolve().parent
PROTOCOL = "rtx2070-fp16-rmsnorm-roofline-v1"
DEVICE_NAME, CAPABILITY = "NVIDIA GeForce RTX 2070", (7, 5)
L2_BYTES, EVICTION_BYTES = 4 * 2**20, 16 * 2**20
DEVICES = {
    "rtx2070": (DEVICE_NAME, PROTOCOL, 448, ("Windows", "Linux")),
    "t4": ("Tesla T4", "tesla-t4-fp16-rmsnorm-roofline-v1", 320, ("Linux",)),
    "l4": ("NVIDIA L4", "nvidia-l4-fp16-rmsnorm-roofline-v1", 300, ("Linux",)),
}
EPSILON, ATOL, RTOL = 1e-5, 0.002, 0.001
SEED, ROUNDS, WARMUPS, RESOLUTION_US = 207575, 120, 12, 0.5
SHAPES = tuple((r, w) for r in (1, 16, 128, 1024, 4096) for w in (4096, 8192))
MODES = ("eager", "graph")
PROFILER_REPLAY = {"eager": "application", "graph": "kernel"}
CUSTOM = ("custom_split", "custom_fused", "candidate_shuffle", "candidate_vector")
OPTIONAL = ("torch_compile", "vllm_cuda", "liger_rms")
BASELINES = (*CUSTOM, "torch_native")
BUILD_NAMES = {"kernel.cu": "rmsnorm_roofline_baseline", "kernel_candidate.cu": "rmsnorm_roofline_candidate"}
def capability(target):
    return (8, 9) if target == "l4" else CAPABILITY


def cache_bytes(target):
    return 48 * 2**20 if target == "l4" else L2_BYTES


def eviction_bytes(target):
    return 4 * cache_bytes(target)


def cuda_flags(target):
    sm = "".join(map(str, capability(target)))
    return ("-O3", f"-gencode=arch=compute_{sm},code=sm_{sm}", "-Xptxas=-v")
METRICS = (
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "gpu__time_duration.sum",
    "sm__cycles_elapsed.avg.per_second",
)
CANARY = (
    (-0.9443359375, 1.4091796875, 0.00988006591796875, -1.55859375),
    (-0.1490478515625, -1.5166015625, 0.26416015625, -0.2314453125),
    (1.787109375, 0.888671875, 1.7763671875, 0.87158203125),
)

BF16_CANARY = (
    (1.78125, 1.1875, -0.296875, 0.71875),
    (1.4296875, 0.53515625, -1.8984375, 0.56640625),
    (-1.8203125, 0.4140625, -0.478515625, 1.25),
)


class GuardError(RuntimeError):
    pass


class ParityError(RuntimeError):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes():
    return {name: sha256(ROOT / name) for name in (Path(__file__).name, *BUILD_NAMES)}


def footprint(rows, width, target="rtx2070"):
    elements = rows * width
    live = 4 * elements + 2 * width
    return {
        "live_tensor_bytes": live,
        "logical_interface_bytes": 8 * elements + 2 * width,
        "exceeds_l2": live > cache_bytes(target),
    }


def plan(target="rtx2070", storage="float16"):
    name, protocol, peak, hosts = DEVICES[target]
    fp16_run = storage == "float16"
    atol, rtol = (ATOL, RTOL) if fp16_run else (0.008, 0.005)
    precision = "FP64" if fp16_run else "FP32"
    return {
        "protocol": protocol if storage == "float16" else protocol.replace("fp16", "bf16-storage"),
        "status": "plan only",
        "device": {
            "name": name, "capability": capability(target), "visible_devices": 1,
            "supported_hosts": list(hosts), "l2_bytes": cache_bytes(target),
            "physical_peak_gb_s": peak,
        },
        "dtype": storage,
        "native_bfloat16": (
            {"status": "supported", "reason": "SM89 supports native BF16; RMS accumulation remains FP32"}
            if target == "l4" else {"status": "unsupported", "reason": "SM75 lacks native BF16"}
        ),
        "arithmetic": {
            ("bfloat16", True): "BF16 on native-capable SM89 hardware, FP32 RMS compute",
            ("bfloat16", False): "BF16 storage, FP32 compute, SM75 (no native BF16 ALU)",
        }.get((storage, target == "l4"), "FP16 storage, FP32 compute"),
        "parity_tolerances": {"atol": atol, "rtol": rtol},
        "epsilon": EPSILON,
        "modes": MODES,
        "matrix": [
            {"case": i, "rows": r, "width": w, "seed": SEED + i, **footprint(r, w, target)}
            for i, (r, w) in enumerate(SHAPES)
        ],
        "arms": {
            "required_custom_controls": CUSTOM if storage == "float16" else ("candidate_shuffle",),
            "default": BASELINES if storage == "float16" else ("candidate_shuffle", "torch_native"),
            "optional_explicit_opt_in": OPTIONAL,
            "framework_parity_failure": "Record the failed mode and exclude the framework from both modes for its shape.",
            "torch_native": [
                "r.add_(x)", "x.copy_(torch.nn.functional.rms_norm(r, (x.shape[-1],), weight=w, eps=1e-5))",
            ],
            "torch_compile": (
                "Full-graph Inductor with nested CUDA graphs disabled. Verify backend entry and both mutations. "
                "Graph capture and parity alone do not establish the kernels executed by Inductor."
            ),
            "vllm_cuda": "Linux vLLM with a registered CUDA operator, recorded version and parity gate.",
            "liger_rms": "Linux with an explicitly pinned installed Liger release, compatible Triton and parity gate.",
        },
        "reference": (
            f"Independent CPU {precision} oracle after exact {storage} residual rounding; exact residual, immutable weight, "
            f"finite output within {atol} + {rtol} * abs(reference), and an exact changed-byte rounding canary."
        ),
        "inputs": (
            f"Torch CPU generator with case seed, x/r FP32 draws cast to {storage}, "
            f"w = (1 + 0.15 * FP32 draw) cast to {storage}, and r[0,0] = -x[0,0]. "
            f"Digest contiguous little-endian {storage} bytes and reuse immutable sources for every arm and round."
        ),
        "timing": {
            "rounds_per_mode_and_shape": ROUNDS, "warmups_per_arm_and_mode": WARMUPS,
            "timing_processes_per_invocation": 1,
            "calls_or_replays_per_sample": 1, "event_resolution_us": RESOLUTION_US,
            "eviction_buffer_bytes": eviction_bytes(target),
            "sequence": "Reset x and r, write the independent eviction buffer, synchronize the stream, then time one call or replay.",
            "caveat": (
                "Eviction is a start-boundary procedure. Later kernels inside one operation can reuse cache. "
                "Eager CUDA events can include gaps between host-fed launches. Each sample is one operator execution."
            ),
            "percentiles": "Nearest rank; null when the requested rank is unresolved. Preserve original event readings.",
            "ordering": "Seeded shuffled arm order within each paired round; eager and graph remain separate.",
        },
        "roofline": {
            "status": "unmeasured", "opt_in": "--profile" if fp16_run else None,
            "eligible": "Custom-arm cases with live x + residual + weight larger than target L2.",
            "throughput_basis": "Measured DRAM read and write bytes divided by summed active profiled GPU duration.",
            "metrics": METRICS,
            "replay_mode": PROFILER_REPLAY.copy(), "cache_control": "none", "clock_control": "none",
            "graph_profiling": "retain graph-level reports with counter results N/A until kernel membership is verified",
            "unresolved": "Missing profiler, permission, metrics or target evidence leaves roofline N/A.",
            "source": "https://docs.nvidia.com/nsight-compute/ProfilingGuide/",
        },
        "cuda_flags": cuda_flags(target),
        "source_sha256": source_hashes(),
    }


def event_reading(us):
    if not math.isfinite(us) or us < 0:
        raise ValueError(f"Invalid CUDA event observation {us}")
    status = "resolved"
    if us == 0:
        status = "zero"
    elif us < RESOLUTION_US:
        status = "below_resolution"
    return {"event_us": us, "event_status": status}


def summarize(records):
    groups = {}
    for row in records:
        key = (row["case"], row["mode"], row["method"])
        groups.setdefault(key, []).append(row)
    summary = []
    for (case, mode, method), rows in sorted(groups.items()):
        raw = sorted(row["event_us"] for row in rows)
        unresolved = sum(value < RESOLUTION_US for value in raw)
        quantiles = {}
        for p in (50, 95, 99):
            value = raw[math.ceil(p * len(raw) / 100) - 1]
            quantiles[f"p{p}_us"] = value if value >= RESOLUTION_US else None
        payload = footprint(*SHAPES[case])["logical_interface_bytes"]
        median = quantiles["p50_us"]
        summary.append({
            "case": case, "mode": mode, "method": method, "samples": len(rows),
            "unresolved": unresolved, **quantiles,
            "estimated_interface_gb_s_at_p50": payload / (median * 1000) if median is not None else None,
        })
    return summary


def fp16(value):
    return struct.unpack("<e", struct.pack("<e", value))[0]


def bf16(value):
    bits, = struct.unpack("<I", struct.pack("<f", value))
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
    return struct.unpack("<f", struct.pack("<I", rounded))[0]


def canary_expected(*, round_residual=True, round_normalized=False, values=CANARY, quantize=fp16):
    x, r, weight = values
    residual = [a + b for a, b in zip(x, r)]
    if round_residual:
        residual = [quantize(value) for value in residual]
    inv = 1 / math.sqrt(sum(value**2 for value in residual) / len(residual) + EPSILON)
    normalized = [value * inv for value in residual]
    if round_normalized:
        normalized = [quantize(value) for value in normalized]
    return residual, [quantize(value * w) for value, w in zip(normalized, weight)]


_NCU_RMS_PARAMS = ("__half *", "__half *", "const __half *", "int", "float")
_NCU_PARAMS = {"add_residual": ("const __half *", "__half *", "int"), "shuffle_rms": _NCU_RMS_PARAMS}
_NCU_LONG = {"ID", "Metric Name", "Metric Unit", "Metric Value"}
_NCU_WIDE = {"ID", *METRICS}
_NCU_BYTES = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9}
_NCU_UNITS = {
    METRICS[0]: _NCU_BYTES, METRICS[1]: _NCU_BYTES,
    METRICS[2]: {"ns": 1, "nsecond": 1, "usecond": 1e3, "msecond": 1e6, "second": 1e9},
    METRICS[3]: {"hz": 1e-6, "cycle/second": 1e-6, "Kcycle/second": 1e-3, "Mcycle/second": 1,
                 "Gcycle/second": 1e3, "cycle/nsecond": 1e3, "cycle/usecond": 1},
}


def ncu_kernel_identity(name):
    """Normalize only known FP16 signatures and specializations."""
    match = re.fullmatch(
        r"(?:void\s+)?(?:(?:<unnamed>|\(anonymous namespace\))::)?"
        r"(?:(add_residual|shuffle_rms)|rms\s*<\s*(?:\(bool\)\s*)?(true|false|1|0)\s*>|"
        r"vector_rms\s*<\s*(?:\(int\)\s*)?(4096|8192)\s*>)\s*\(([^()\r\n]*)\)", name.strip())
    if not match:
        return None
    plain, flag, width, arguments = match.groups()
    params = (" ".join(arg.replace("*", " * ").split()) for arg in arguments.split(","))
    signature = tuple({"__half const *": "const __half *"}.get(param, param) for param in params)
    if width:
        return f"vector_rms<{width}>" if signature == ("__half *", "__half *", "const __half *", "float") else None
    if flag:
        boolean = {"0": "false", "1": "true"}.get(flag, flag)
        return f"rms<{boolean}>" if signature == _NCU_RMS_PARAMS else None
    return plain if signature == _NCU_PARAMS[plain] else None


def _ncu_header(report):
    try:
        records = iter(list(csv.reader(io.StringIO(report), strict=True)))
    except csv.Error as error:
        raise ValueError(f"Malformed Nsight Compute CSV: {error}") from error
    columns = next((row for row in records if _NCU_LONG.issubset(row) or _NCU_WIDE.issubset(row)), None)
    if columns is None:
        raise ValueError("Nsight Compute CSV has no required metric columns")
    fields = set(columns)
    if len(fields) != len(columns):
        raise ValueError("Nsight Compute CSV has duplicate column names")
    wide = _NCU_WIDE <= fields
    if wide and _NCU_LONG <= fields:
        raise ValueError("Nsight Compute CSV has an ambiguous metric schema")
    return columns, wide, records


def _ncu_rows(report):
    columns, wide, records = _ncu_header(report)
    rows = []
    for values in records:
        if not any(map(str.strip, values)) or (len(values) == 1 and values[0].lstrip().startswith("==")):
            continue
        if len(values) != len(columns):
            raise ValueError("Nsight Compute CSV has a ragged record")
        rows.append(dict(zip(columns, values)))
    if wide and (not rows or rows[0]["ID"].strip()):
        raise ValueError("Nsight Compute raw CSV is missing its metric units row")
    return set(columns), rows.pop(0) if wide else None, rows


def _check_ncu_context(fields, wide, rows):
    """Long reports join one row per metric, so all extra columns must agree for each ID."""
    if any(not row["ID"].strip() for row in rows):
        raise ValueError("Nsight Compute CSV data row has no target ID")
    context = fields & {"Process ID", "Process Name", "Host Name", "Context", "Context ID", "Stream",
                        "Stream ID", "Device", "Device ID"}
    wide_identity = context | (fields & {"Kernel Name", "Launch ID", "Grid Size", "Block Size"})
    identity = wide_identity if wide else fields - _NCU_LONG
    identities, contexts = {}, set()
    for row in rows:
        identifier = row["ID"].strip()
        signature = tuple(row[key].strip() for key in identity)
        if not all(signature) or identities.setdefault(identifier, signature) != signature:
            raise ValueError(f"Incomplete or conflicting Nsight Compute target identity for {identifier}")
        contexts.add(tuple(row[key].strip() for key in context))
    if len(contexts) > 1:
        raise ValueError("Nsight Compute targets have different execution contexts")


def _ncu_value(metric, row, units):
    unit, raw_value = (units[metric], row[metric]) if units else (row["Metric Unit"], row["Metric Value"])
    if unit not in _NCU_UNITS[metric]:
        raise ValueError(f"unexpected Nsight Compute unit for {metric}: {unit!r}")
    raw_value = raw_value.strip()
    if not re.fullmatch(r"[+]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)"
                        r"(?:[eE][+-]?[0-9]+)?", raw_value):
        raise ValueError(f"invalid Nsight Compute value for {metric}: {raw_value!r}")
    value = float(raw_value.replace(",", ""))
    if not math.isfinite(value):
        raise ValueError(f"invalid Nsight Compute value for {metric}: {value}")
    normalized = value * _NCU_UNITS[metric][unit]
    if not math.isfinite(normalized):
        raise ValueError(f"non-finite normalized Nsight Compute value for {metric}: {value} {unit}")
    return normalized


def _ncu_targets(rows, units, expected_kernel_names):
    targets, names = {}, {}
    for row in rows:
        identifier, name = row["ID"].strip(), row.get("Kernel Name")
        measured = targets.setdefault(identifier, {})
        if name and names.setdefault(identifier, name) != name:
            raise ValueError(f"Nsight Compute target {identifier} has conflicting kernel identities")
        for metric in METRICS if units else (row["Metric Name"],):
            if metric not in _NCU_UNITS:
                continue
            if not name and expected_kernel_names:
                raise ValueError(f"Nsight Compute target {identifier} has no kernel identity")
            if metric in measured:
                raise ValueError(f"duplicate Nsight Compute metric {metric} for target {identifier}")
            measured[metric] = _ncu_value(metric, row, units)
    return targets, names


def _ncu_counters(targets, names):
    dram_bytes = sum(metrics[METRICS[0]] + metrics[METRICS[1]] for metrics in targets.values())
    durations = [metrics[METRICS[2]] for metrics in targets.values()]
    duration_ns = sum(durations)
    clocks = [metrics[METRICS[3]] for metrics in targets.values()]
    if not math.isfinite(dram_bytes) or not math.isfinite(duration_ns):
        raise ValueError("non-finite Nsight Compute aggregate DRAM bytes or duration")
    if min(durations, default=0) <= 0 or dram_bytes <= 0 or min(clocks) <= 0:
        raise ValueError("Nsight Compute requires positive duration, DRAM traffic and SM clock")
    throughput = dram_bytes / duration_ns
    if not 0 < throughput < math.inf:
        raise ValueError("Nsight Compute throughput must be positive and finite")
    return {"dram_bytes": dram_bytes, "active_duration_ns": duration_ns, "achieved_dram_gb_s": throughput,
            "achieved_sm_clock_mhz_by_target": clocks, "target_metrics_csv_ids": list(targets),
            "target_kernel_names": names}


def parse_ncu(report, expected_targets, *, expected_kernel_names=()):
    """Accept only complete named metric sets with explicit, convertible units."""
    fields, units, rows = _ncu_rows(report)
    _check_ncu_context(fields, units is not None, rows)
    targets, names = _ncu_targets(rows, units, expected_kernel_names)
    if len(targets) != expected_targets:
        raise ValueError(f"expected {expected_targets} profiled targets, got {len(targets)}")
    if expected_kernel_names:
        identities = [ncu_kernel_identity(name) for name in names.values()]
        if None in identities or sorted(identities) != sorted(expected_kernel_names):
            raise ValueError(f"Nsight Compute kernel identity mismatch: expected {expected_kernel_names}, got {names}")
    if any(metrics.keys() != _NCU_UNITS.keys() for metrics in targets.values()):
        raise ValueError("required Nsight Compute counters are missing")
    return _ncu_counters(targets, names)


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_json(path, value):
    """Publish complete JSON at an exclusive path using a same-directory temporary file."""
    payload = json.dumps(value, allow_nan=False, indent=2) + "\n"
    descriptor, staged = tempfile.mkstemp(prefix=f"{path.name}.", suffix=".partial", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(payload)
        os.link(staged, path)
    finally:
        Path(staged).unlink(missing_ok=True)


def append_jsonl(path, values):
    with path.open("a", encoding="utf-8") as stream:
        for row in values:
            stream.write(json.dumps(row, allow_nan=False) + "\n")


def command(argv, *, output=None, env=None, timeout=30, check=True, include_stderr=False):
    """Capture exact argv, exit status and separate raw stdout/stderr for live commands."""
    argv = list(map(str, argv))
    if output is not None:
        write_json(output.with_suffix(".command.json"), {"argv": argv, "cwd": str(Path.cwd())})
    try:
        result = subprocess.run(argv, capture_output=True, timeout=timeout, env=env, check=False)
    except (OSError, subprocess.SubprocessError) as error:
        if output is not None:
            output.with_suffix(".stdout.txt").write_bytes(getattr(error, "stdout", None) or b"")
            stderr = getattr(error, "stderr", None) or b""
            output.with_suffix(".stderr.txt").write_bytes(stderr + b"\n" + str(error).encode())
            write_json(output.with_suffix(".status.json"), {"error": type(error).__name__})
        raise GuardError(f"{argv[0]} could not execute: {error}") from error
    if output is not None:
        output.with_suffix(".stdout.txt").write_bytes(result.stdout)
        output.with_suffix(".stderr.txt").write_bytes(result.stderr)
        write_json(output.with_suffix(".status.json"), {"returncode": result.returncode})
    stdout = result.stdout.decode(errors="replace")
    stderr = result.stderr.decode(errors="replace")
    if result.returncode and check:
        detail = stderr.strip() or stdout.strip()
        if output is not None:
            detail = f"{detail[-1000:]} (complete logs: {output}.stdout.txt and {output}.stderr.txt)"
        raise GuardError(f"{argv[0]} exited {result.returncode}: {detail}")
    return result.returncode, stdout + stderr if include_stderr else stdout


def require_device(target="rtx2070"):
    name, _, peak, hosts = DEVICES[target]
    system = platform.system()
    if system not in hosts:
        raise GuardError(f"Expected native {' or '.join(hosts)} with {name} CUDA; found {system}")
    if sys.byteorder != "little":
        raise GuardError("Canonical input digests require a little-endian host")
    try:
        import torch
    except ImportError as error:
        raise GuardError(f"CUDA PyTorch is not importable: {error}") from error
    if not torch.version.cuda:
        raise GuardError("Torch has no CUDA build (torch.version.cuda is unset)")
    if not torch.cuda.is_available():
        raise GuardError("torch.cuda.is_available() is false")
    count = torch.cuda.device_count()
    if count != 1:
        raise GuardError(f"Expected one visible CUDA device; found {count}")
    props = torch.cuda.get_device_properties(0)
    if props.name != name or (props.major, props.minor) != capability(target):
        raise GuardError(f"Expected {name} {capability(target)}; found {props.name} sm_{props.major}{props.minor}")
    if not callable(getattr(torch.nn.functional, "rms_norm", None)):
        raise GuardError("Installed Torch lacks torch.nn.functional.rms_norm")
    observed_l2 = getattr(props, "L2_cache_size", None)
    if observed_l2 is not None and observed_l2 != cache_bytes(target):
        raise GuardError(f"Expected {cache_bytes(target)} bytes L2; Torch reports {observed_l2} bytes")
    return torch, {
        "name": props.name, "capability": list(capability(target)), "total_memory_bytes": props.total_memory,
        "uuid": str(props.uuid) if getattr(props, "uuid", None) else None,
        "l2_bytes_specification": cache_bytes(target), "l2_bytes_reported_by_torch": observed_l2,
        "physical_peak_gb_s_specification": peak, "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "torch_git_version": getattr(torch.version, "git_version", None),
        "torch_build_config": torch.__config__.show(), "python": sys.version, "platform": platform.platform(),
    }


def require_toolchain(torch, logs=None, target="rtx2070"):
    from torch.utils.cpp_extension import CUDA_HOME, get_cxx_compiler

    def probe(args, stem, **kwargs):
        return command(args, output=logs / stem if logs else None, **kwargs)[1]

    if not CUDA_HOME:
        raise GuardError("torch.utils.cpp_extension.CUDA_HOME is unset")
    if os.environ.get("PYTORCH_NVCC"):
        raise GuardError("Unset PYTORCH_NVCC so the verified CUDA_HOME compiler is used")
    nvcc = Path(CUDA_HOME) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
    if not nvcc.is_file() or not os.access(nvcc, os.X_OK):
        raise GuardError(f"CUDA_HOME nvcc is missing or non-executable: {nvcc}")
    compiler = shutil.which(get_cxx_compiler())
    if not compiler:
        raise GuardError(f"Host compiler {get_cxx_compiler()!r} was not found on PATH")
    ninja = shutil.which("ninja")
    if not ninja:
        raise GuardError("Ninja was not found on PATH")
    version = probe([nvcc, "--version"], "nvcc-version").strip()
    toolkit = re.search(r"release (\d+\.\d+)", version)
    torch_cuda = re.match(r"\d+\.\d+", torch.version.cuda)
    if not toolkit or not torch_cuda or toolkit[1] != torch_cuda[0]:
        raise GuardError(f"CUDA_HOME nvcc release must match Torch CUDA {torch.version.cuda}; got {version!r}")
    required_arch = "sm_" + "".join(map(str, capability(target)))
    if required_arch not in probe([nvcc, "--list-gpu-code"], "nvcc-targets").split():
        raise GuardError(f"{nvcc} cannot target {required_arch}")
    if os.name == "nt" and not os.environ.get("VSCMD_ARG_TGT_ARCH") == "x64":
        raise GuardError("Run from a Visual Studio x64 Native Tools command prompt")
    ccbin = os.environ.get("CC")
    if ccbin and not shutil.which(ccbin):
        raise GuardError(f"Set CC to a valid host compiler executable; could not resolve {ccbin!r}")
    if os.name == "nt":
        # MSVC emits its version on stderr and exits nonzero because no source is supplied.
        compiler_version = probe([compiler, "/Bv"], "host-compiler-version", check=False, include_stderr=True)
        if "Microsoft" not in compiler_version or not re.search(r"\d+\.\d+\.\d+", compiler_version):
            raise GuardError(f"Could not read the MSVC version from {compiler} /Bv")
    else:
        compiler_version = probe([compiler, "--version"], "host-compiler-version")
    return {
        "nvcc": str(nvcc), "nvcc_version": version, "host_compiler": compiler,
        "host_compiler_version": compiler_version.strip(),
        "cc_override": ccbin, "ninja": ninja,
        "ninja_version": probe([ninja, "--version"], "ninja-version").strip(),
        "cuda_flags": cuda_flags(target),
    }


def telemetry(device, output):
    executable = shutil.which("nvidia-smi")
    if not executable:
        return {"status": "unavailable", "reason": "nvidia-smi was not found on PATH"}
    fields = ("uuid", "name", "driver_version", "clocks.current.sm", "clocks.current.memory",
              "temperature.gpu", "pstate")
    try:
        _, stdout = command(
            [executable, "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"],
            output=output,
        )
    except GuardError as error:
        return {"status": "unavailable", "reason": str(error)}
    rows = [dict(zip(fields, map(str.strip, row))) for row in csv.reader(stdout.splitlines())]
    matches = [row for row in rows if row.get("uuid") == device["uuid"]] if device["uuid"] else [
        row for row in rows if row.get("name") == device["name"]
    ]
    if len(matches) != 1:
        return {"status": "unavailable", "reason": "Could not uniquely match nvidia-smi device"}
    return {"status": "snapshot", "utc": utc_now(), "clock_units": "MHz", **matches[0]}


def python_child(*args):
    return [sys.executable, "-B", str(Path(__file__).resolve()), *map(str, args)]


def build_child(source, output, target="rtx2070"):
    from torch.utils.cpp_extension import load

    build = output / BUILD_NAMES[source]
    build.mkdir()
    extension = load(
        name=BUILD_NAMES[source], sources=[str(ROOT / source)], build_directory=str(build),
        extra_cuda_cflags=list(cuda_flags(target)), extra_cflags=["/O2"] if os.name == "nt" else ["-O3"],
        with_cuda=True, verbose=True,
    )
    binary = Path(extension.__file__).resolve()
    write_json(build / "module.json", {"name": BUILD_NAMES[source], "binary": str(binary), "sha256": sha256(binary)})


def load_built(output, source):
    name = BUILD_NAMES[source]
    info = json.loads((output / name / "module.json").read_text(encoding="utf-8"))
    binary = Path(info["binary"])
    if info["name"] != name or binary.parent != (output / name).resolve() or sha256(binary) != info["sha256"]:
        raise GuardError(f"Extension binary provenance mismatch for {source}")
    spec = importlib.util.spec_from_file_location(name, binary)
    if spec is None or spec.loader is None:
        raise GuardError(f"Could not load extension from {binary}")
    extension = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extension)
    return extension


def custom_arms(output, methods=CUSTOM):
    baseline = load_built(output, "kernel.cu") if any(method.startswith("custom_") for method in methods) else None
    candidate = load_built(output, "kernel_candidate.cu") if any(method.startswith("candidate_") for method in methods) else None
    arms = {}
    for method in methods:
        if method.startswith("custom_"):
            # The frozen baseline pybind interface exposes positional arguments only.
            arms[method] = lambda x, r, w, fused=method == "custom_fused": baseline.run(x, r, w, EPSILON, fused)
        else:
            variant = method.removeprefix("candidate_")
            arms[method] = lambda x, r, w, variant=variant: candidate.run(x, r, w, EPSILON, variant)
    return arms


def error_chain(error):
    pending, seen = [error], set()
    while pending:
        item = pending.pop()
        if item is not None and id(item) not in seen:
            seen.add(id(item))
            children = [exc for exc in (item.__cause__, item.__context__) if exc is not None]
            # Python 3.10 has no built-in exception group type.
            members = getattr(item, "exceptions", ())
            if isinstance(members, tuple):
                children.extend(child for child in members if isinstance(child, BaseException))
            yield item, children
            pending.extend(children)


def sticky_cuda_error(error):
    signals = (
        "illegal memory access", "device-side assert", "context is destroyed", "invalid context",
        "context is invalid", "unspecified launch failure", "misaligned address", "illegal instruction",
        "hardware stack error", "launch timed out", "cuda_error_context_is_destroyed",
    )
    return any(signal in str(item).lower() for item, _ in error_chain(error) for signal in signals)


def backend_diagnostic(item, mode):
    message = str(item)
    primary = "CUDA error: operation not permitted when stream is capturing"
    footer = ("\nCUDA kernel errors might be asynchronously reported at some other API call, "
              "so the stacktrace below might be incorrect.\nFor debugging consider passing CUDA_LAUNCH_BLOCKING=1")
    if mode == "graph" and message.rstrip("\n") == primary + footer:
        return primary
    return message


def blocking_cuda_error(error, mode):
    if sticky_cuda_error(error):
        return True
    diagnostic = re.compile(
        r"\b(?:cuda|hip)(?:\s+(?:runtime|driver|kernel|launch))*\s+(?:returned\s+)?"
        r"(?:error\b|failure\b)\s*:?\s*"
        r"|\b(?:cuda|hip)\s+out of memory\b|\b(?:cuda|hip)(?:_error_|error[A-Z])\w*"
        r"|\[\s*(?:cuda|hip)\s*\]\s*:?\s*",
        re.IGNORECASE,
    )
    allowed = ("no kernel image is available for execution on the device",)
    if mode == "graph":
        allowed += (
            "operation not permitted when stream is capturing",
            "operation failed due to a previous error during capture",
        )
    for item, _ in error_chain(error):
        for line in backend_diagnostic(item, mode).splitlines():
            match = diagnostic.search(line)
            if match:
                if line[match.end():].strip().rstrip(".").lower() not in allowed:
                    return True
            elif (re.search(r"\b(?:cuda|hip)\b", line, re.IGNORECASE)
                  and re.search(r"\b(?:errors?|failed|failure|fault|status|invalid)\b", line, re.IGNORECASE)):
                return True
    return False


def optional_backend_error(error, mode):
    if blocking_cuda_error(error, mode):
        return False
    found_leaf = False
    for item, children in error_chain(error):
        cls = type(item)
        if children and (
            isinstance(item, getattr(builtins, "BaseExceptionGroup", ()))
            or cls.__module__ == "torch._dynamo.exc" and cls.__name__ in ("BackendCompilerFailed", "Unsupported")
            or cls.__module__.startswith("triton.") and cls.__name__ in ("CompilationError", "PTXASError", "OutOfResources")
        ):
            continue
        if not isinstance(item, (ImportError, NotImplementedError)):
            if not isinstance(item, RuntimeError):
                return False
            message = backend_diagnostic(item, mode).strip().lower().removesuffix(".")
            reason = re.sub(r"^(?:(?:cuda|hip)(?: runtime)? error: |triton error \[(?:cuda|hip)\]: )", "", message)
            if not (
                reason == "no kernel image is available for execution on the device"
                or mode == "graph" and reason == "operation not permitted when stream is capturing"
                or re.fullmatch(r"could not run '[\w:.]+' with arguments from the 'cuda' backend", message)
            ):
                return False
        if not children:
            found_leaf = True
    return found_leaf


def optional_arms(torch, native, requested, output, liger_version):
    arms, statuses = {}, {}
    for method in OPTIONAL:
        if method not in requested:
            statuses[method] = {"status": "not_requested"}
            continue
        if method in ("vllm_cuda", "liger_rms") and platform.system() == "Windows":
            reason = (
                "vLLM CUDA distribution requires Linux; native Windows is unsupported."
                if method == "vllm_cuda" else
                "This Liger adapter requires the stock Triton CUDA distribution, which does not support native Windows."
            )
            statuses[method] = {"status": "unsupported", "reason": reason}
            continue
        try:
            if method == "torch_compile":
                import torch._dynamo as dynamo
                from torch._inductor.compile_fx import compile_fx

                if dynamo.config.suppress_errors or os.environ.get("TORCHDYNAMO_DISABLE") == "1":
                    raise GuardError("TorchDynamo is disabled or configured to suppress backend failures")
                triton_version = importlib.metadata.version("triton")
                limit = "recompile_limit" if hasattr(dynamo.config, "recompile_limit") else "cache_size_limit"
                compiler_limit = max(getattr(dynamo.config, limit), 2 * len(SHAPES))
                setattr(dynamo.config, limit, compiler_limit)
                os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(output / "inductor-cache")
                calls = []

                def build_inductor(graph, inputs):
                    compiled = compile_fx(graph, inputs, config_patches={"triton.cudagraphs": False})
                    calls.append(str(graph.graph))
                    return compiled

                compiled = torch.compile(native, backend=build_inductor, fullgraph=True, dynamic=False)
                arms[method] = lambda x, r, w: compiled(x, r, w)
                statuses[method] = {
                    "status": "preflight_passed", "triton_version": triton_version, "inductor_graphs": calls,
                    limit: compiler_limit, "nested_cudagraphs": False, "fullgraph": True,
                    "graph_evidence": "capture and arithmetic parity only; executed-kernel trace unavailable",
                }
            elif method == "vllm_cuda":
                version = importlib.metadata.version("vllm")
                from vllm import _custom_ops

                if not torch._C._dispatch_has_kernel_for_dispatch_key("_C::fused_add_rms_norm", "CUDA"):
                    raise GuardError("vLLM _C::fused_add_rms_norm has no registered CUDA kernel")
                vllm_op = _custom_ops.fused_add_rms_norm
                arms[method] = lambda x, r, w: vllm_op(x, r, w, EPSILON)
                statuses[method] = {
                    "status": "preflight_passed", "version": version, "registration_source": _custom_ops.__file__,
                    "registration_source_sha256": sha256(Path(_custom_ops.__file__)),
                }
            else:
                import inspect

                version = importlib.metadata.version("liger-kernel")
                if version != liger_version:
                    raise GuardError(f"Expected installed liger-kernel {liger_version}; found {version}")
                from liger_kernel.transformers.functional import liger_rms_norm

                parameters = inspect.signature(liger_rms_norm).parameters
                if not {"eps", "offset", "casting_mode", "in_place"}.issubset(parameters):
                    raise GuardError(f"Liger RMSNorm does not expose the required explicit arithmetic controls: {parameters}")

                def liger(x, r, w):
                    r.add_(x)
                    y = liger_rms_norm(r, w, eps=EPSILON, offset=0.0, casting_mode="gemma", in_place=False)
                    if y.dtype != x.dtype:
                        raise ParityError(f"Liger RMSNorm returned {y.dtype}; expected {x.dtype}")
                    x.copy_(y)

                source = Path(inspect.getfile(liger_rms_norm))
                arms[method] = liger
                statuses[method] = {
                    "status": "preflight_passed", "version": version, "triton_version": importlib.metadata.version("triton"),
                    "source": str(source), "source_sha256": sha256(source), "signature": str(parameters),
                    "casting_mode": "gemma", "weight_offset": 0.0,
                }
        except (ImportError, OSError, AttributeError, RuntimeError, ValueError) as error:
            if blocking_cuda_error(error, "preflight") or (
                any(isinstance(item, RuntimeError) and not isinstance(item, GuardError) for item, _ in error_chain(error))
                and not optional_backend_error(error, "preflight")
            ):
                raise
            arms.pop(method, None)
            statuses[method] = {"status": "unsupported", "reason": f"{type(error).__name__}: {error}"}
    return arms, statuses


def seed_inputs(torch, case, rows, width, storage="float16"):
    dtype = getattr(torch, storage)
    generator = torch.Generator(device="cpu").manual_seed(SEED + case)
    x = torch.randn((rows, width), generator=generator, dtype=torch.float32).to(dtype)
    r = torch.randn((rows, width), generator=generator, dtype=torch.float32).to(dtype)
    w = (1 + 0.15 * torch.randn((width,), generator=generator, dtype=torch.float32)).to(dtype)
    r[0, 0] = -x[0, 0]
    return x, r, w


def input_digest(tensor):
    length = tensor.numel() * tensor.element_size()
    if tensor.device.type != "cpu" or not tensor.is_contiguous():
        raise GuardError("Input fingerprint requires a contiguous CPU tensor")
    return hashlib.sha256(ctypes.string_at(tensor.data_ptr(), length)).hexdigest()


class Case:
    def __init__(self, torch, index, rows, width, stream, eviction, storage="float16"):
        self.torch, self.index, self.shape = torch, index, (rows, width)
        self.stream, self.eviction = stream, eviction
        self.cpu = seed_inputs(torch, index, rows, width, storage)
        self.seed_x, self.seed_r, self.seed_w = (tensor.to("cuda") for tensor in self.cpu)
        self.x, self.r, self.w = (tensor.clone() for tensor in (self.seed_x, self.seed_r, self.seed_w))
        self.weight_digest = input_digest(self.cpu[2])

    def inputs(self):
        return dict(zip(("x", "r", "w"), (input_digest(tensor) for tensor in self.cpu)))

    def reset(self):
        self.x.copy_(self.seed_x)
        self.r.copy_(self.seed_r)

    def prepare(self):
        self.reset()
        self.eviction.add_(1)
        self.stream.synchronize()

    def eager(self, arm):
        return arm(self.x, self.r, self.w)

    def capture(self, method, arm):
        self.reset()
        self.eager(arm)
        self.reset()
        self.stream.synchronize()
        graph = self.torch.cuda.CUDAGraph()
        with self.torch.cuda.graph(graph, stream=self.stream):
            selected = self.eager(arm)
        if method in ("candidate_shuffle", "candidate_vector") and selected != method.removeprefix("candidate_"):
            raise ParityError(f"{method} selected {selected!r} during graph capture")
        return graph.replay

    def verify_seed(self, action):
        self.reset()
        selected = action()
        torch = self.torch
        x, r, w = self.cpu
        largest = 0.0
        half = x.dtype == torch.float16
        reference_dtype = torch.float64 if half else torch.float32
        atol, rtol = (ATOL, RTOL) if half else (0.008, 0.005)
        # The largest matrix can exceed one GiB of temporary host memory with a full FP64 oracle.
        for offset in range(0, self.shape[0], 128):
            span = slice(offset, offset + 128)
            expected_r = (x[span].to(reference_dtype) + r[span].to(reference_dtype)).to(x.dtype)
            z = expected_r.to(reference_dtype)
            expected_x = z * (z.square().mean(dim=1, keepdim=True) + EPSILON).rsqrt() * w.to(reference_dtype)
            actual_x = self.x[span].cpu().double()
            actual_r = self.r[span].cpu()
            if not torch.equal(actual_r, expected_r):
                raise ParityError(f"case {self.index}: residual mismatch in rows starting at {offset}")
            tolerance_fraction = ((actual_x - expected_x).abs() / (atol + rtol * expected_x.abs())).max().item()
            if not math.isfinite(tolerance_fraction) or tolerance_fraction > 1:
                raise ParityError(
                    f"case {self.index}: output tolerance fraction {tolerance_fraction} in rows starting at {offset}"
                )
            largest = max(largest, tolerance_fraction)
        if input_digest(self.w.cpu()) != self.weight_digest:
            raise ParityError(f"case {self.index}: the method altered the weight")
        return {"selected_variant": selected, "residual_exact": True, "max_tolerance_fraction": largest}

    def verify_canary(self, action):
        torch = self.torch
        width = self.shape[1]
        values, quantize = (BF16_CANARY, bf16) if self.x.dtype == torch.bfloat16 else (CANARY, fp16)
        r_expected, x_expected = canary_expected(values=values, quantize=quantize)

        def repeated(values):
            return torch.tensor(values, dtype=self.x.dtype, device="cuda").repeat(width // len(values))

        self.x.copy_(repeated(values[0]).expand_as(self.x))
        self.r.copy_(repeated(values[1]).expand_as(self.r))
        w_expected = repeated(values[2])
        self.w.copy_(w_expected)
        action()
        if not torch.equal(self.x, repeated(x_expected).expand_as(self.x)):
            dtype_label = "BF16" if self.x.dtype == torch.bfloat16 else "FP16"
            raise ParityError(f"case {self.index}: changed-input canary disagrees with final {dtype_label} rounding")
        if not torch.equal(self.r, repeated(r_expected).expand_as(self.r)):
            raise ParityError(f"case {self.index}: changed-input canary residual differs")
        if not torch.equal(self.w, w_expected):
            raise ParityError(f"case {self.index}: changed-input canary weight changed")
        self.w.copy_(self.seed_w)

    def recover_stream(self):
        self.stream.synchronize()
        self.reset()
        self.w.copy_(self.seed_w)
        self.stream.synchronize()
        if self.w[0].item() != self.cpu[2][0].item():
            raise RuntimeError("Stream recovery weight readback differed from the FP16 seed")

    def sample(self, action, start, end):
        self.prepare()
        start.record(self.stream)
        action()
        end.record(self.stream)
        end.synchronize()
        return event_reading(start.elapsed_time(end) * 1000)


def timing_failure(output, context, error):
    row = {**context, "error_type": type(error).__name__, "reason": str(error)}
    append_jsonl(output / "timing-failures.jsonl", [row])
    label = f"case {row['case']}, {row['mode']}, {row['method']}, {row['phase']}"
    if row["phase"] == "sample":
        label += f", round {row['round']}, order {row['order']}"
    return RuntimeError(f"{label}: {error}")


def record_optional_eligibility(output, optional_state, row):
    optional_state.setdefault("shape_eligibility", []).append(row)
    append_jsonl(output / "arm-shape-eligibility.jsonl", [row])


def _verify_mode(case, method, mode, action, eligibility):
    compile_count = len(eligibility[method]["inductor_graphs"]) if method == "torch_compile" else None
    evidence = case.verify_seed(action)
    selected = evidence["selected_variant"]
    if mode == "eager" and method in CUSTOM[2:] and selected != method.removeprefix("candidate_"):
        raise ParityError(f"{method} selected {selected!r} in eager mode")
    if (method == "torch_compile" and mode == "eager"
            and len(eligibility[method]["inductor_graphs"]) <= compile_count):
        raise ParityError("TorchDynamo did not invoke the Inductor backend for this static shape")
    case.verify_canary(action)
    return evidence


def _parity_exclusion(case, method, mode, error, identity):
    label = f"case {identity['case']}, {method}, {mode}"
    if isinstance(error, ParityError) and method in CUSTOM:
        raise ParityError(f"{label}: {error}") from error
    exclude = isinstance(error, ParityError) or (method in OPTIONAL and optional_backend_error(error, mode))
    if not exclude or blocking_cuda_error(error, mode):
        raise RuntimeError(f"{label}: {error}") from error
    try:
        case.recover_stream()
    except Exception as recovery_error:
        raise RuntimeError(f"{label}: CUDA stream recovery failed after {error}: {recovery_error}") from recovery_error
    return {**identity, "method": method, "failed_mode": mode,
            "status": "ineligible_in_both_modes", "error_type": type(error).__name__,
            "reason": str(error), "stream_recovered": True}


def _verified_actions(case, identity, arms, eligibility, output, exclusions):
    actions = {mode: {} for mode in MODES}
    for method, arm in arms.items():
        checks = []
        actions["eager"][method] = functools.partial(case.eager, arm)
        for mode in MODES:
            try:
                if mode == "graph":
                    actions[mode][method] = case.capture(method, arm)
                evidence = _verify_mode(case, method, mode, actions[mode][method], eligibility)
            except Exception as error:
                exclusion = _parity_exclusion(case, method, mode, error, identity)
                for mode_actions in actions.values():
                    mode_actions.pop(method, None)
                exclusions.append(exclusion)
                append_jsonl(output / "parity-exclusions.jsonl", [exclusion])
                if method in OPTIONAL:
                    record_optional_eligibility(output, eligibility[method], exclusion)
                break
            checks.append({**identity, "method": method, "mode": mode, "changed_input_exact": True, **evidence})
        else:
            append_jsonl(output / "parity.jsonl", checks)
            if method in OPTIONAL:
                record_optional_eligibility(
                    output, eligibility[method], {**identity, "method": method, "status": "eligible_in_both_modes"},
                )
    return actions


def _case_samples(case, identity, actions, stream, start, end, output, timing_log):
    for mode in MODES:
        for method, action in actions[mode].items():
            context = {**identity, "pid": os.getpid(), "mode": mode, "method": method, "phase": "warmup"}
            try:
                for _ in range(WARMUPS):
                    case.prepare()
                    action()
                stream.synchronize()
            except Exception as error:
                raise timing_failure(output, context, error) from error
        rng = random.Random(f"{SEED}:{identity['case']}:{mode}")
        for turn in range(ROUNDS):
            methods = list(actions[mode])
            rng.shuffle(methods)
            for pos, method in enumerate(methods):
                sample = {
                    **identity, "pid": os.getpid(), "mode": mode, "round": turn, "order": pos, "method": method,
                }
                try:
                    sample.update(case.sample(actions[mode][method], start, end))
                except Exception as error:
                    raise timing_failure(output, {**sample, "phase": "sample"}, error) from error
                timing_log.write(json.dumps(sample, allow_nan=False) + "\n")
                timing_log.flush()
                yield sample


def run_timings(torch, output, arms, eligibility, *, target="rtx2070", **case_options):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    all_records, exclusions = [], []
    with (
        (output / "timings.jsonl").open("x", encoding="utf-8") as timing_log,
        torch.inference_mode(),
        torch.cuda.stream(stream),
    ):
        eviction = torch.arange(eviction_bytes(target) // 4, device="cuda", dtype=torch.int32)
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        # Events are lazily initialized on their first record.
        start.record(stream)
        end.record(stream)
        stream.synchronize()
        for index, (rows, width) in enumerate(SHAPES):
            case = Case(torch, index, rows, width, stream, eviction, **case_options)
            identity = {"case": index, "rows": rows, "width": width}
            append_jsonl(output / "inputs.jsonl", [{**identity, "seed": SEED + index, "sha256": case.inputs()}])
            actions = _verified_actions(case, identity, arms, eligibility, output, exclusions)
            all_records.extend(_case_samples(case, identity, actions, stream, start, end, output, timing_log))
            del actions, case
    return summarize(all_records), exclusions


def profile_target(output, case_index, method, mode, target="rtx2070", storage="float16"):
    torch, device = require_device(target)
    from torch.cuda.profiler import profile as cuda_profile
    start_device = json.loads((output / "runtime.json").read_text(encoding="utf-8"))["device"]
    if device != start_device:
        raise GuardError("Profiler target device or Torch environment differs from the timing process")
    arm = custom_arms(output, (method,))[method]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode(), torch.cuda.stream(stream):
        eviction = torch.arange(eviction_bytes(target) // 4, device="cuda", dtype=torch.int32)
        case = Case(torch, case_index, *SHAPES[case_index], stream, eviction, storage)
        with (output / "inputs.jsonl").open(encoding="utf-8") as log:
            expected = next(record for line in log if (record := json.loads(line))["case"] == case_index)
        if case.inputs() != expected["sha256"]:
            raise GuardError("Profiler target input fingerprint differs from the timing process")
        action = functools.partial(case.eager, arm)
        if mode == "graph":
            action = case.capture(method, arm)
        for _ in range(WARMUPS):
            case.prepare()
            action()
        case.prepare()
        with cuda_profile():
            action()
            stream.synchronize()


def run_profiles(output, target="rtx2070"):
    _, _, peak, _ = DEVICES[target]
    ncu = shutil.which("ncu")
    if not ncu:
        return {"status": "unavailable", "reason": "Nsight Compute CLI ncu was not found on PATH"}
    directory = output / "ncu"
    directory.mkdir()
    profile_rows = []
    try:
        _, version = command([ncu, "--version"], output=directory / "version")
    except GuardError as error:
        return {"status": "unavailable", "reason": str(error)}
    config = ["--cache-control", "none", "--clock-control", "none", "--profile-from-start", "off"]
    replay_options = {mode: ["--replay-mode", replay] for mode, replay in PROFILER_REPLAY.items()}
    replay_options["graph"].extend(["--graph-profiling", "graph"])
    for mode in MODES:
        for index, (rows, width) in enumerate(SHAPES):
            working_set = footprint(rows, width, target)
            if not working_set["exceeds_l2"]:
                continue
            for method in CUSTOM:
                stem = directory / f"{rows}x{width}-{method}-{mode}"
                report = stem.with_suffix(".ncu-rep")
                row = {"case": index, "mode": mode, "method": method, **working_set}
                argv = [
                    ncu, *config, *replay_options[mode], "--metrics", ",".join(METRICS), "--export", stem,
                    *python_child("--_profile-target", str(index), method, mode, "--output", output, "--device", target),
                ]
                try:
                    command(argv, output=stem, timeout=240)
                    if not report.is_file():
                        raise GuardError("Nsight Compute produced no .ncu-rep")
                    row.update({"raw_report": report.name, "report_sha256": sha256(report)})
                    _, raw = command(
                        [ncu, "--import", report, "--csv", "--page", "raw",
                         "--print-units", "base", "--print-kernel-base", "demangled"],
                        output=directory / (stem.name + "-metrics"), timeout=60,
                    )
                    if mode == "graph":
                        row.update({
                            "status": "identity_unverified",
                            "reason": "Graph-level metric export does not establish which CUDA kernel nodes executed",
                        })
                    else:
                        expected = {
                            "custom_split": ("add_residual", "rms<false>"),
                            "custom_fused": ("rms<true>",),
                            "candidate_shuffle": ("shuffle_rms",),
                            "candidate_vector": (f"vector_rms<{width}>",),
                        }[method]
                        counters = parse_ncu(raw, len(expected), expected_kernel_names=expected)
                        row.update({
                            "status": "counter_verified", **counters,
                            "fraction_of_spec_peak": counters["achieved_dram_gb_s"] / peak,
                        })
                except (GuardError, ValueError, OSError) as error:
                    row.update({"status": "unavailable", "reason": str(error)})
                    profile_rows.append(row)
                    append_jsonl(directory / "counters.jsonl", [row])
                    return {
                        "status": "incomplete", "reason": "Stopped profiling after the first failed target",
                        "version": version.strip(), "options": config, "replay_options": replay_options, "targets": profile_rows,
                    }
                profile_rows.append(row)
                append_jsonl(directory / "counters.jsonl", [row])
    status = "partial" if any(row["status"] == "identity_unverified" for row in profile_rows) else "completed"
    return {"status": status, "version": version.strip(), "options": config, "replay_options": replay_options, "targets": profile_rows}


def run_live(output, requested, liger_version, profile, target="rtx2070", storage="float16"):
    output.mkdir()
    frozen = plan(target, storage)
    write_json(output / "invocation.json", {
        "pid": os.getpid(), "argv": list(sys.orig_argv), "cwd": str(Path.cwd()),
        "utc": utc_now(), "plan": frozen,
    })
    try:
        torch, device = require_device(target)
        toolchain = require_toolchain(torch, logs=output, target=target)
        write_json(output / "runtime.json", {"device": device, "toolchain": toolchain})
        before = telemetry(device, output / "nvidia-smi-before")
        env = {**os.environ, "TORCH_CUDA_ARCH_LIST": ".".join(map(str, capability(target)))}
        sources = BUILD_NAMES if storage == "float16" else ("kernel_candidate.cu",)
        for source in sources:
            name = BUILD_NAMES[source]
            command(
                python_child("--_build-extension", source, "--output", output, "--device", target, "--storage", storage),
                output=output / (name + "-build"), env=env, timeout=600,
            )
        arms = custom_arms(output, frozen["arms"]["required_custom_controls"])

        def native(x, r, w):
            r.add_(x)
            y = torch.nn.functional.rms_norm(r, (x.shape[-1],), weight=w, eps=EPSILON)
            if y.dtype != x.dtype:
                raise ParityError(f"Torch RMSNorm returned {y.dtype}; expected {x.dtype}")
            x.copy_(y)

        arms["torch_native"] = native
        external, eligibility = optional_arms(torch, native, requested, output, liger_version)
        arms.update(external)
        write_json(output / "arm-eligibility.json", eligibility)
        summary, exclusions = run_timings(torch, output, arms, eligibility, target=target, storage=storage)
        for state in eligibility.values():
            if state["status"] == "preflight_passed":
                state["status"] = "evaluated"
        after = telemetry(device, output / "nvidia-smi-after")
        if source_hashes() != frozen["source_sha256"]:
            raise GuardError("Benchmark sources changed while timing")
        roofline = run_profiles(output, target) if profile else {"status": "not_requested"}
        if source_hashes() != frozen["source_sha256"]:
            raise GuardError("Benchmark sources changed while profiling")
        receipt = {
            "status": "completed", "protocol": frozen["protocol"], "origin": "physical-run",
            "pid": os.getpid(), "device": device, "toolchain": toolchain,
            "clock_snapshots": {"before": before, "after": after},
            "arm_eligibility": eligibility, "parity_exclusions": exclusions,
            "timing_summary": summary, "roofline": roofline,
        }
        write_json(output / "receipt.json", receipt)
        return receipt
    except Exception:
        (output / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--print-plan", action="store_true", help="print protocol JSON without importing Torch (default)")
    mode.add_argument("--check-runtime", action="store_true", help="query CUDA identity and compiler availability")
    mode.add_argument("--run", action="store_true", help="build, verify parity, and time the matrix on the gated CUDA host")
    mode.add_argument("--_build-extension", choices=BUILD_NAMES, help=argparse.SUPPRESS)
    mode.add_argument("--_profile-target", nargs=3, metavar=("CASE", "METHOD", "MODE"), help=argparse.SUPPRESS)
    parser.add_argument("--device", choices=DEVICES, default="rtx2070")
    parser.add_argument("--storage", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--output", type=Path, help="new output directory, required for --run")
    parser.add_argument("--optional-arm", action="append", choices=OPTIONAL, default=[])
    parser.add_argument("--liger-version", help="exact installed liger-kernel version for --optional-arm liger_rms")
    parser.add_argument("--profile", action="store_true", help="also collect custom-arm Nsight Compute counters")
    args = parser.parse_args(argv)
    child = args._build_extension or args._profile_target
    if args.storage == "bfloat16" and args.profile:
        parser.error("Nsight targets currently validate FP16 kernel signatures only")
    if (bool(args.output) != bool(args.run or child)):
        parser.error("--run requires --output and --output requires --run")
    if (args.optional_arm or args.profile or args.liger_version) and not args.run:
        parser.error("optional arms and --profile require --run")
    if bool(args.liger_version) != ("liger_rms" in args.optional_arm):
        parser.error("--optional-arm liger_rms requires an exact --liger-version")
    if args.output:
        args.output = args.output.absolute()
    if args.run and args.output.exists():
        parser.error(f"refusing to reuse output directory that already exists: {args.output}")
    try:
        if child:
            invocation = json.loads((args.output / "invocation.json").read_text(encoding="utf-8"))
            if invocation["plan"] != json.loads(json.dumps(plan(args.device, args.storage))):
                raise GuardError("Worker plan differs from the timing invocation")
            if args._build_extension:
                require_device(args.device)
                build_child(args._build_extension, args.output, args.device)
            else:
                case_index, method, mode = args._profile_target
                index = int(case_index)
                if method not in CUSTOM or mode not in MODES or not 0 <= index < len(SHAPES):
                    raise GuardError("Invalid profiler target")
                if not footprint(*SHAPES[index], args.device)["exceeds_l2"]:
                    raise GuardError("Profiler target does not exceed target L2")
                profile_target(args.output, index, method, mode, args.device, args.storage)
            return 0
        if args.check_runtime:
            torch, device = require_device(args.device)
            result = {"status": "runtime metadata checked", "device": device, "toolchain": require_toolchain(torch, target=args.device)}
        elif args.run:
            receipt = run_live(args.output, args.optional_arm, args.liger_version, args.profile, args.device, args.storage)
            result = {
                "status": receipt["status"], "receipt": str(args.output / "receipt.json"),
                "roofline": receipt["roofline"]["status"],
                "framework_parity_exclusions": len(receipt["parity_exclusions"]),
                "optional_arms": {arm: detail["status"] for arm, detail in receipt["arm_eligibility"].items()},
            }
        else:
            result = plan(args.device, args.storage)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except GuardError as error:
        print(f"runtime gate: {error}", file=sys.stderr)
        return 2
    except ParityError as error:
        print(f"parity gate: {error}", file=sys.stderr)
        return 4
    except Exception as error:
        print(f"benchmark failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 5


if __name__ == "__main__":
    sys.exit(main())
