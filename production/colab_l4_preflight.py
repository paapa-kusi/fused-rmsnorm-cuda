"""Run the pinned Colab L4 preflight and print a bounded JSON diagnostic."""
import argparse
from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

BUNDLE_SHA256 = "e848aa6e4d76eb1ca3fa8ab1a66663d4eb5bee2580961bcfe22d9e1871f16ab4"
TARGET = {"name": "NVIDIA L4", "capability": "8.9"}
REASONS = (
    ("this bundle requires Linux", "os_mismatch"),
    ("No module named 'torch'", "torch_missing"),
    ("CUDA-enabled PyTorch", "torch_cuda_unavailable"),
    ("exactly one visible CUDA device", "cuda_device_count"),
    ("expected NVIDIA L4", "cuda_device_mismatch"),
    ("rms_norm is required", "torch_rms_norm_missing"),
    ("PYTORCH_NVCC override", "nvcc_override_unsupported"),
    ("could not locate a CUDA toolkit", "cuda_toolkit_missing"),
    ("could not determine nvcc CUDA release", "nvcc_version_unreadable"),
    ("CUDA major versions differ", "cuda_major_mismatch"),
    ("nvcc cannot emit sm_89", "nvcc_sm89_unavailable"),
    ("manifest or source fingerprint mismatch", "bundle_fingerprint_mismatch"),
)


def capture(args, timeout=8):
    return subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=timeout)


def stdout(args):
    try:
        result = capture(args)
        return result.stdout if result.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def matched(value, pattern):
    return value if isinstance(value, str) and re.fullmatch(pattern, value) else None


def gpu_name(name):
    return matched(name, r"(?:NVIDIA|Tesla|Quadro|GeForce) [A-Za-z0-9 ._()+-]{1,60}")


def probe():
    gpu = []
    for row in csv.reader(stdout(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version",
                                  "--format=csv,noheader,nounits"]).splitlines()):
        if len(row) == 3:
            name, capability, driver = (item.strip() for item in row)
            gpu.append({"name": gpu_name(name),
                        "capability": matched(capability, r"[0-9]{1,2}\.[0-9]"),
                        "driver_version": matched(driver, r"[0-9]{2,5}(?:\.[0-9]{1,5}){1,3}")})
    deps = {"nvidia_smi_on_path": bool(shutil.which("nvidia-smi")),
            "nvcc_on_path": bool(shutil.which("nvcc")), "ninja_on_path": bool(shutil.which("ninja")),
            "cxx_on_path": bool(shutil.which(os.environ.get("CXX", "c++"))),
            "nvcc_override_set": bool(os.getenv("PYTORCH_NVCC")),
            "torch_importable": False, "torch_version": None, "torch_cuda": None,
            "torch_rms_norm": None, "torch_cuda_available": None, "torch_visible_devices": None,
            "torch_device_0": None, "torch_toolkit_found": None, "toolkit_nvcc_executable": None,
            "toolkit_nvcc_release": None, "toolkit_nvcc_sm89": None}
    try:
        import torch
    except Exception:
        return {"gpu": gpu, "dependencies": deps, "system": sys.platform}
    deps["torch_importable"] = True
    deps["torch_version"] = matched(torch.__version__, r"[0-9][0-9A-Za-z.+_-]{0,49}")
    deps["torch_cuda"] = matched(torch.version.cuda, r"[0-9]+\.[0-9]+(?:\.[0-9]+)?")
    deps["torch_rms_norm"] = callable(getattr(torch.nn.functional, "rms_norm", None))
    try:
        deps["torch_cuda_available"] = torch.cuda.is_available()
        deps["torch_visible_devices"] = torch.cuda.device_count()
        if deps["torch_visible_devices"]:
            major, minor = torch.cuda.get_device_capability(0)
            deps["torch_device_0"] = {"name": gpu_name(torch.cuda.get_device_name(0)),
                                     "capability": f"{major}.{minor}"}
    except Exception:
        pass
    try:
        from torch.utils.cpp_extension import CUDA_HOME
        deps["torch_toolkit_found"] = bool(CUDA_HOME)
        if CUDA_HOME:
            nvcc = shutil.which(str(Path(CUDA_HOME) / "bin" / "nvcc"))
            deps["toolkit_nvcc_executable"] = bool(nvcc)
            if nvcc:
                version = re.search(r"release (\d+\.\d+)", stdout([nvcc, "--version"]))
                codes = stdout([nvcc, "--list-gpu-code"])
                deps["toolkit_nvcc_release"] = version[1] if version else None
                deps["toolkit_nvcc_sm89"] = "sm_89" in codes.split() if codes else None
    except Exception:
        pass
    return {"gpu": gpu, "dependencies": deps, "system": sys.platform}


def runtime_inventory():
    raw = stdout([sys.executable, "-B", str(Path(__file__).resolve()), "--inventory"])
    try:
        return json.loads(raw)
    except ValueError:
        return {"inventory_status": "unavailable"}


def failure_reason(stderr):
    for line in stderr.splitlines():
        if not line.startswith("STOP: "):
            continue
        for marker, reason in REASONS:
            if marker in line:
                return reason
        if "required executable missing:" in line:
            name = Path(line.rsplit("required executable missing:", 1)[1].strip()).name
            return {"nvcc": "nvcc_missing", "ninja": "ninja_missing"}.get(name, "host_compiler_missing")
    return "unclassified_preflight_failure"


def preflight(child):
    report = {"stage": "check_runtime", "target": TARGET, "child_exit": None}
    try:
        result = capture([sys.executable, "-B", str(child), "--check-runtime"], timeout=60)
        report["child_exit"] = result.returncode
        if result.returncode == 0:
            return 0, {**report, "status": "passed", "reason": None}
        reason = failure_reason(result.stderr)
        code = result.returncode if result.returncode > 0 else 2
    except subprocess.TimeoutExpired:
        code, reason = 124, "preflight_timeout"
    except OSError:
        code, reason = 2, "preflight_launch_failed"
    return code, {**report, "status": "failed", "reason": reason, "runtime": runtime_inventory()}


def check_bundle(path):
    try:
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != BUNDLE_SHA256:
            return 2, {"status": "failed", "stage": "bundle", "reason": "bundle_checksum_mismatch"}
        with tempfile.TemporaryDirectory(prefix="colab-l4-preflight-") as temp:
            # Only the exact pinned, locally reviewed ZIP can reach extraction.
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                archive.extractall(temp)
            return preflight(Path(temp) / "compare_colab_native.py")
    except (OSError, zipfile.BadZipFile):
        return 2, {"status": "failed", "stage": "bundle", "reason": "bundle_unreadable"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--bundle", type=Path)
    group.add_argument("--inventory", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.inventory:
        with redirect_stdout(sys.stderr):
            report = probe()
        code = 0
    else:
        code, report = check_bundle(args.bundle)
    print(json.dumps(report, indent=2, sort_keys=True))
    return code


if __name__ == "__main__":
    sys.exit(main())
