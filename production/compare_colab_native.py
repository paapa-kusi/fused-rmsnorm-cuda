"""Source-only FP16 split/fused/PyTorch benchmark for a predeclared Colab GPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys
import zipfile

import compare_sm75 as core

ROOT = Path(__file__).resolve().parent
BASE = "2dbe76f15131530da321eb8bc18abc2bb2de6d69"
PROTOCOL = "colab-native-fp16-inplace-v1"
SOURCES = ("compare_colab_native.py", "compare_sm75.py", "kernel.cu")
TARGETS = {
    "l4": {"id": "l4", "name": "NVIDIA L4", "capability": [8, 9], "arch": "sm_89"},
    "t4": {"id": "t4", "name": "Tesla T4", "capability": [7, 5], "arch": "sm_75"},
}


def manifest_for(target):
    arch = TARGETS[target]["arch"]
    return {"protocol": PROTOCOL, "base_commit": BASE, "target": TARGETS[target],
            "system": "Linux", "device_count": 1,
            "compiler_flags": ["-O3", f"-gencode=arch=compute_{arch[3:]},code={arch}"],
            "source_sha256": {name: core._sha256(ROOT / name) for name in SOURCES}}


def package(target, output):
    manifest = manifest_for(target)
    files = {name: (ROOT / name).read_bytes() for name in SOURCES}
    for name, data in files.items():
        if hashlib.sha256(data).hexdigest() != manifest["source_sha256"][name]:
            raise ValueError(f"source changed during packaging: {name}")
    files["manifest.json"] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    with zipfile.ZipFile(output, "x") as archive:
        for name, data in sorted(files.items()):
            archive.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)


def read_manifest():
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    if manifest != manifest_for(manifest["target"]["id"]):
        raise ValueError("bundle manifest or source fingerprint mismatch")
    return manifest


def plan(manifest):
    shared = core.plan()
    keys = ("dtype", "tensors", "mutations", "epsilon", "contract", "tolerance",
            "methods", "native_baseline", "timing", "graph_probe", "matrix")
    spec = {name: shared[name] for name in keys}
    spec["timing"] = {key: value for key, value in shared["timing"].items()
                      if key not in ("performed_in_p0", "seed_note")}
    spec["seed_manifest"] = {key: core.seed_manifest()[key] for key in ("cases", "recipe", "arm_order")}
    spec["matrix"] = [{**shape, "role": "odd-width-control" if shape["width"] % 2 else "aligned-control"}
                      for shape in shared["matrix"]]
    spec["matrix_scope"] = "fixed Colab comparison matrix including an odd width; no RTX 2070 result"
    return {**manifest, **spec}


def validate_device(facts, target):
    if facts.get("system") != "Linux":
        raise ValueError("this bundle requires Linux")
    if (not isinstance(facts.get("torch_cuda"), str)
            or not re.fullmatch(r"[0-9]+\.[0-9]+(?:\.[0-9]+)?", facts["torch_cuda"])
            or facts.get("cuda_available") is not True):
        raise ValueError("CUDA-enabled PyTorch with a visible working CUDA runtime is required")
    if type(facts.get("device_count")) is not int or facts["device_count"] != 1:
        raise ValueError("exactly one visible CUDA device is required")
    if (facts.get("name"), facts.get("capability")) != (target["name"], target["capability"]):
        raise ValueError(f"expected {target['name']} ({target['arch']}), got "
                         f"{facts.get('name')} {facts.get('capability')}")
    if facts.get("rms_norm_callable") is not True:
        raise ValueError("torch.nn.functional.rms_norm is required")


def validate_nvcc(version, codes, torch_cuda, arch):
    release = re.search(r"release (\d+)\.(\d+)", version)
    if not release:
        raise ValueError("could not determine nvcc CUDA release")
    if release[1] != torch_cuda.split(".")[0]:
        raise ValueError("nvcc and PyTorch CUDA major versions differ")
    if arch not in codes.split():
        raise ValueError(f"nvcc cannot emit {arch} native code")


def executable(name):
    path = shutil.which(name)
    if not path:
        raise ValueError(f"required executable missing: {name}")
    return path


def check_runtime(manifest):
    if platform.system() != manifest["system"]:
        raise ValueError("this bundle requires Linux")
    import torch

    available = torch.cuda.is_available()
    count = torch.cuda.device_count() if available else 0
    facts = {"system": "Linux", "torch": torch.__version__, "torch_cuda": torch.version.cuda,
             "cuda_available": available, "device_count": count,
             "rms_norm_callable": callable(getattr(torch.nn.functional, "rms_norm", None))}
    if count == 1:
        facts["name"] = torch.cuda.get_device_name(0)
        facts["capability"] = list(torch.cuda.get_device_capability(0))
    validate_device(facts, manifest["target"])

    from torch.utils import cpp_extension

    if os.getenv("PYTORCH_NVCC"):
        raise ValueError("PYTORCH_NVCC override is unsupported for this bundle")
    if not cpp_extension.CUDA_HOME:
        raise ValueError("PyTorch could not locate a CUDA toolkit")
    nvcc = executable(str(Path(cpp_extension.CUDA_HOME) / "bin" / "nvcc"))
    ninja = executable("ninja")
    compiler = executable(cpp_extension.get_cxx_compiler())
    nvcc_host_compiler = executable(os.environ["CC"]) if os.environ.get("CC") else None
    nvcc_version = core._run([nvcc, "--version"]).strip()
    codes = core._run([nvcc, "--list-gpu-code"])
    validate_nvcc(nvcc_version, codes, facts["torch_cuda"], manifest["target"]["arch"])
    uuid = getattr(torch.cuda.get_device_properties(0), "uuid", None)
    return {"facts": facts, "target": manifest["target"], "sources": manifest["source_sha256"],
            "python": platform.python_version(), "gpu_uuid": str(uuid) if uuid else None,
            "driver_version": core.driver_version(), "torch_git_version": getattr(torch.version, "git_version", None),
            "torch_cuda_arch_list": torch.cuda.get_arch_list(),
            "nvcc_path": nvcc, "nvcc_version": nvcc_version, "nvcc_gpu_codes": codes.split(),
            "ninja_path": ninja, "ninja_version": core._run([ninja, "--version"]).strip(),
            "nvcc_host_compiler_override": nvcc_host_compiler,
            "cxx_path": compiler, "cxx_version": core._run([compiler, "--version"]).strip(),
            "status": "preflight only; extension build and CUDA parity unverified"}


def verify_report(report, manifest):
    if report["receipt_sha256"] != core.seal(report):
        raise ValueError("receipt checksum mismatch")
    if report["schema"] != PROTOCOL or report["plan"] != plan(manifest) or report["status"] != "completed":
        raise ValueError("receipt does not match the frozen bundle plan")
    runtime = report["runtime"]
    if runtime["target"] != manifest["target"] or runtime["sources"] != manifest["source_sha256"]:
        raise ValueError("runtime provenance does not match the bundle")
    validate_device(runtime["facts"], manifest["target"])
    validate_nvcc(runtime["nvcc_version"], " ".join(runtime["nvcc_gpu_codes"]),
                  runtime["facts"]["torch_cuda"], manifest["target"]["arch"])
    if not re.fullmatch(r"[a-f0-9]{64}", report["extension_binary_sha256"]):
        raise ValueError("missing extension binary hash")
    core.validate_input_digests(report["inputs"])
    core.validate_parity_records(report["parity"], core.MODES)
    core.validate_parity_records(report["graph_probe"], ("graph",), exact_output=True)
    core.validate_records(report["records"])
    for sequence, row in enumerate(report["records"]):
        if row["sequence"] != sequence or type(row["us_per_call"]) not in (int, float):
            raise ValueError("invalid timing sequence or timing type")
    if report["summary"] != core.summarize(report["records"]) or report["paired"] != core.paired_ratios(report["records"]):
        raise ValueError("summary does not match the raw timing records")
    return {"records": len(report["records"]), "parity_records": len(report["parity"]),
            "graph_probe_records": len(report["graph_probe"]), "origin_verified": False}


def run(manifest, lock, output):
    output = output.absolute()
    build_dir = output.with_name(output.name + ".build")
    if output.exists() or output.is_symlink() or build_dir.exists() or build_dir.is_symlink():
        raise ValueError("use a fresh output and build directory")
    runtime = check_runtime(manifest)
    if runtime != lock:
        raise ValueError("runtime differs from the approved preflight JSON")

    import torch
    from torch.utils.cpp_extension import load

    frozen_plan = plan(manifest)
    build_dir.mkdir(mode=0o700)
    ext = load(name=f"portfolio_colab_{manifest['target']['id']}_fp16",
               sources=[str(ROOT / "kernel.cu")], build_directory=str(build_dir),
               extra_cuda_cflags=manifest["compiler_flags"], verbose=False)
    binary_hash = core._sha256(Path(ext.__file__))
    before = core.clock_observation()
    with torch.inference_mode():
        states = [core.TorchCase(torch, ext, index, shape) for index, shape in enumerate(core.shapes())]
        inputs = [state.inputs for state in states]
        core.validate_input_digests(inputs)
        parity, probes, records = core.run_protocol(states)
    after = core.clock_observation()
    if manifest != read_manifest():
        raise ValueError("bundle changed during execution")
    report = {"schema": PROTOCOL, "origin": "live-run", "status": "completed",
              "plan": frozen_plan, "runtime": runtime, "invocation": list(sys.orig_argv),
              "extension_binary_sha256": binary_hash, "inputs": inputs,
              "clock_observations": {"before_protocol": before, "after_protocol": after},
              "parity": parity, "graph_probe": probes, "records": records,
              "summary": core.summarize(records), "paired": core.paired_ratios(records)}
    report["receipt_sha256"] = core.seal(report)
    verify_report(report, manifest)
    core.write_report_exclusive(output, report)
    return {"status": "completed", "output": str(output), "receipt_sha256": report["receipt_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--package", choices=TARGETS, metavar="TARGET")
    actions.add_argument("--print-plan", action="store_true")
    actions.add_argument("--check-runtime", action="store_true")
    actions.add_argument("--run", action="store_true")
    actions.add_argument("--verify-report", type=Path)
    parser.add_argument("--runtime-lock", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if bool(args.output) != bool(args.run or args.package) or bool(args.runtime_lock) != args.run:
        parser.error("--package requires --output; --run requires --output and --runtime-lock")
    try:
        if args.package:
            package(args.package, args.output)
            result = {"output": str(args.output), "sha256": core._sha256(args.output)}
        else:
            manifest = read_manifest()
            if args.print_plan:
                result = {**plan(manifest), "status": "dry run; no measurements"}
            elif args.check_runtime:
                result = check_runtime(manifest)
            elif args.verify_report:
                result = verify_report(json.loads(args.verify_report.read_text(encoding="utf-8")), manifest)
            else:
                lock = json.loads(args.runtime_lock.read_text(encoding="utf-8"))
                result = run(manifest, lock, args.output)
        print(json.dumps(result, indent=2, allow_nan=False))
    except Exception as error:
        print(f"STOP: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
