"""Compare the installed wheel on an L4 using retained CUDA inputs from a real workload."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
from random import Random
import shutil
import subprocess
from statistics import median


def matched_methods(torch, rms, destination):
    from liger_kernel.ops.rms_norm import LigerRMSNormFunction

    from benchmarks.third_party.vllm_rmsnorm.check import build

    nvcc = shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError("nvcc is required to build the pinned vLLM baseline")
    version = subprocess.check_output([nvcc, "--version"], text=True)
    vllm, identity = build(torch, destination / "vllm-build", {"nvcc": nvcc, "nvcc_version": version}, arch="89")
    (destination / "vllm.json").write_text(json.dumps(identity, indent=2))

    def eager(x, residual, weight):
        total = x + residual
        return torch.nn.functional.rms_norm(total, (total.shape[-1],), weight, 1e-5), total

    def liger(x, residual, weight):
        total = x + residual
        norm = LigerRMSNormFunction.apply(total, weight, 1e-5, 0.0, "gemma", False)
        return norm, total

    def vendored(x, residual, weight):
        norm, total = x.clone(), residual.clone()
        vllm(norm, total, weight, 1e-5)
        return norm, total

    return {"wheel": rms.forward, "torch_eager": eager, "torch_compile": torch.compile(eager, fullgraph=True),
            "liger": liger, "vllm_functional": vendored}


def launch_methods(torch, methods, tensors):
    launches = {}
    caller = torch.cuda.current_stream()
    side = torch.cuda.Stream()
    side.wait_stream(caller)
    with torch.cuda.stream(side):
        for method in methods.values():
            for _ in range(3):
                method(*tensors)
    caller.wait_stream(side)
    for name, method in methods.items():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = method(*tensors)
        launches[name] = (graph, output)
    return launches


def oracle(tensors):
    x, residual, weight = tensors
    total = x + residual
    fp64 = total.double()
    return (fp64 * (fp64.square().mean(-1, keepdim=True) + 1e-5).rsqrt() * weight.double()).to(x.dtype), total


def validate_outputs(torch, expected, actual):
    limit = 0.012 if expected[0].dtype == torch.bfloat16 else 0.002
    torch.testing.assert_close(actual[0], expected[0], atol=limit, rtol=limit)
    torch.testing.assert_close(actual[1], expected[1], atol=0, rtol=0)


def verify_launches(torch, methods, graphs, tensors):
    x, *_ = tensors
    saved = x.clone()
    for source in (saved, -saved):
        x.copy_(source)
        expected = oracle(tensors)
        for name, method in methods.items():
            validate_outputs(torch, expected, method(*tensors))
            graph, output = graphs[name]
            graph.replay()
            validate_outputs(torch, expected, output)
    x.copy_(saved)
    torch.cuda.synchronize()


def times(torch, methods, graphs, tensors, rounds):
    eviction = torch.zeros(192 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    rand = Random(27193)
    for mode in ("eager", "graph"):
        for round_index in range(rounds):
            order = list(methods)
            rand.shuffle(order)
            for position, name in enumerate(order):
                eviction.add_(1)
                begin.record()
                if mode == "eager":
                    output = methods[name](*tensors)
                else:
                    graphs[name][0].replay()
                end.record()
                end.synchronize()
                duration = begin.elapsed_time(end) * 1000
                if not duration > 0:
                    raise RuntimeError("CUDA event elapsed time did not resolve")
                yield {"mode": mode, "round": round_index, "position": position, "method": name, "us": duration}
                if mode == "eager":
                    del output


def make_tensors(torch, path, dtype):
    from safetensors.torch import load_file

    values = load_file(path)
    x, residual, weight = (values[name].to(device="cuda", dtype=dtype).contiguous()
                           for name in ("x", "residual", "weight"))
    if x.ndim != 2 or x.shape != residual.shape or weight.shape != x.shape[1:]:
        raise RuntimeError("Workload needs matching activation and residual matrices and one weight vector")
    return x, residual, weight


def require_l4(torch, rms):
    if not torch.cuda.is_available() or torch.cuda.get_device_name() != "NVIDIA L4":
        raise RuntimeError("This benchmark requires NVIDIA L4")
    if torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("Unexpected device capability")
    module = Path(rms.__file__).resolve()
    installed = importlib.metadata.distribution("fused-rmsnorm-cuda").locate_file("fused_rmsnorm_cuda/__init__.py")
    if module != Path(installed).resolve():
        raise RuntimeError("Run against the installed wheel outside the source checkout")
    rms.load_cuda_training()
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="Safetensors with x, residual and weight from a real workload")
    parser.add_argument("out", type=Path)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--rounds", type=int, default=120)
    args = parser.parse_args()
    if args.rounds < 100:
        parser.error("At least 100 rounds are required")

    import torch
    import fused_rmsnorm_cuda as rms

    module = require_l4(torch, rms)
    tensors = make_tensors(torch, args.inputs, getattr(torch, args.dtype))
    args.out.mkdir()
    info = {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "dtype": args.dtype, "shape": list(tensors[0].shape),
            "inputs_sha256": hashlib.sha256(args.inputs.read_bytes()).hexdigest(),
            "package_sha256": hashlib.sha256(module.read_bytes()).hexdigest(),
            "package_cuda_sha256": hashlib.sha256(module.with_name("kernel_training.cu").read_bytes()).hexdigest()}
    (args.out / "runtime.json").write_text(json.dumps(info, indent=2))
    with torch.inference_mode():
        methods = matched_methods(torch, rms, args.out)
        graphs = launch_methods(torch, methods, tensors)
        verify_launches(torch, methods, graphs, tensors)
        rows = list(times(torch, methods, graphs, tensors, args.rounds))
    with (args.out / "timings.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for mode in ("eager", "graph"):
        for name in methods:
            sample = sorted(row["us"] for row in rows if row["mode"] == mode and row["method"] == name)
            print(mode, name, f"p50={median(sample):.3f} µs", f"p95={sample[-(len(sample) // 20 + 1)]:.3f} µs")


if __name__ == "__main__":
    main()
