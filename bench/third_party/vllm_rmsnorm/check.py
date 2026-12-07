"""Source verification and untimed admission for the vendored SM75 FP16 operator."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "upstream"
REVISION = "132765e3560659ff63ebd236203672e991b70e08"
NAME = "rmsnorm_vllm_0201_sm75"
EPSILON = 1e-5
ATOL, RTOL = 0.002, 0.001
CUDA_FLAGS = (
    "-O3", "-gencode=arch=compute_75,code=sm_75",
    "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "--expt-relaxed-constexpr", "--expt-extended-lambda", "-Xptxas=-v",
)
CANARY = (
    (-0.9443359375, 1.4091796875, 0.00988006591796875, -1.55859375),
    (-0.1490478515625, -1.5166015625, 0.26416015625, -0.2314453125),
    (1.787109375, 0.888671875, 1.7763671875, 0.87158203125),
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sources():
    hashes = {}
    for line in (ROOT / "UPSTREAM.sha256").read_text().splitlines():
        digest, path = line.split("  ", 1)
        if sha256(UPSTREAM / path) != digest:
            raise RuntimeError(f"Vendored vLLM hash mismatch: {path}")
        hashes[path] = digest
    actual = {str(path.relative_to(UPSTREAM)) for path in UPSTREAM.rglob("*") if path.is_file()}
    if actual != hashes.keys():
        raise RuntimeError("Vendored manifest does not match upstream file set")
    return hashes


def _require_compiler(torch, cuda_home, headers, ninja_available):
    if not torch.version.cuda:
        raise RuntimeError("Current Torch has no CUDA build (torch.version.cuda is unset)")
    if os.getenv("PYTORCH_NVCC"):
        raise RuntimeError("Unset PYTORCH_NVCC to use the verified CUDA_HOME compiler")
    if not cuda_home or not (Path(cuda_home) / "bin/nvcc").is_file():
        raise RuntimeError("CUDA toolkit nvcc is missing from CUDA_HOME/bin")
    if not ninja_available:
        raise RuntimeError("Ninja is unavailable in this Torch environment")
    header = "torch/headeronly/util"
    for name in ("Float8_e4m3fn.h", "Float8_e4m3fnuz.h"):
        if not any((Path(path) / header / name).is_file() for path in headers):
            raise RuntimeError(f"Current Torch does not ship {header}/{name}")
    nvcc = Path(cuda_home) / "bin/nvcc"
    codes = subprocess.check_output([str(nvcc), "--list-gpu-code"], text=True).split()
    if "sm_75" not in codes:
        raise RuntimeError("nvcc does not support sm_75")
    return nvcc


def build(torch, directory):
    """Build against the caller's Torch in a new directory and record its identity."""
    from torch.utils.cpp_extension import CUDA_HOME, include_paths, is_ninja_available, load

    hashes = verify_sources()
    binding = ROOT / "binding.cpp"
    binding_hash = sha256(binding)
    nvcc = _require_compiler(torch, CUDA_HOME, include_paths(), is_ninja_available())
    directory.mkdir()
    binary_path = load(
        name=NAME, sources=[str(binding), str(UPSTREAM / "csrc/layernorm_kernels.cu")],
        build_directory=str(directory), with_cuda=True, extra_cflags=["-O3"],
        extra_cuda_cflags=list(CUDA_FLAGS), is_python_module=False, verbose=True,
    )
    binary = Path(binary_path).resolve()
    if verify_sources() != hashes or sha256(binding) != binding_hash:
        raise RuntimeError("vLLM sources changed during the build")
    identity = {
        "version": "0.20.1", "upstream_commit": REVISION, "upstream_sha256": hashes,
        "binding_sha256": binding_hash, "validation_sha256": sha256(ROOT / "check.py"),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "torch_git_version": torch.version.git_version,
        "nvcc": str(nvcc), "nvcc_version": subprocess.check_output([str(nvcc), "--version"], text=True),
        "cuda_flags": CUDA_FLAGS, "batch_invariant_env": os.getenv("VLLM_BATCH_INVARIANT"),
        "binary": str(binary), "binary_sha256": sha256(binary),
    }
    (directory / "module.json").write_text(json.dumps(identity, indent=2) + "\n")
    return torch.ops.rmsnorm_vllm_0201_sm75.fused_add_rms_norm.default, identity


def references(x, residual, weight):
    # Use an independent host oracle for the rounded CUDA contract.
    rounded = (x.double() + residual.double()).half()
    z = rounded.double()
    direct = z * (z.square().mean(dim=-1, keepdim=True) + EPSILON).rsqrt() * weight.double()

    # vLLM RMSNorm.forward_static promotes before addition and casts before weight.
    native_sum = x.float() + residual.float()
    norm = native_sum * (native_sum.square().mean(dim=-1, keepdim=True) + EPSILON).rsqrt()
    return rounded, direct, norm.half() * weight


def _parity_gate(residual_exact, weight_exact, fraction, exact, canary):
    return residual_exact and weight_exact and math.isfinite(fraction) and fraction <= 1 and (exact or not canary)


def check_outputs(torch, inputs, outputs, *, canary):
    expected_r, direct, native = references(*inputs)
    x, r, w = outputs
    residual_exact = torch.equal(r, expected_r)
    weight_exact = torch.equal(w, inputs[2])
    fraction = ((x.double() - direct).abs() / (ATOL + RTOL * direct.abs())).max().item()
    native_fraction = (
        (x.double() - native.double()).abs() / (ATOL + RTOL * native.double().abs())
    ).max().item()
    direct_exact = torch.equal(x, direct.half())
    native_exact = torch.equal(x, native)
    direct_gate = _parity_gate(residual_exact, weight_exact, fraction, direct_exact, canary)
    native_gate = _parity_gate(residual_exact, weight_exact, native_fraction, native_exact, canary)
    return {
        "residual_exact": residual_exact,
        "weight_exact": weight_exact,
        "direct_max_tolerance_fraction": fraction if math.isfinite(fraction) else None,
        "direct_exact": direct_exact,
        "python_native_max_tolerance_fraction": native_fraction if math.isfinite(native_fraction) else None,
        "python_native_exact": native_exact,
        "python_native_gate": native_gate,
        "rounded_gate": direct_gate,
    }


def fixture(torch, rows, width):
    x, r, w = (
        torch.tensor(values, dtype=torch.float16).repeat(width // len(values))
        for values in CANARY
    )
    return x.expand(rows, width), r.expand(rows, width), w


def smoke(torch, op):
    generator = torch.Generator().manual_seed(207575)
    report = []
    with torch.inference_mode():
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for rows, width in ((1, 4096), (256, 8192)):
                seed = tuple(
                    torch.randn(shape, generator=generator).half()
                    for shape in ((rows, width), (rows, width), (width,))
                )
                changed = fixture(torch, rows, width)
                buffers = tuple(tensor.to("cuda") for tensor in seed)

                def eager():
                    op(*buffers, EPSILON)

                eager()
                for tensor, original in zip(buffers, seed):
                    tensor.copy_(original)
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    eager()
                for mode, action in (("eager", eager), ("graph", graph.replay)):
                    for is_canary, inputs in ((False, seed), (True, changed)):
                        for tensor, original in zip(buffers, inputs):
                            tensor.copy_(original)
                        action()
                        checks = check_outputs(torch, inputs, tuple(t.cpu() for t in buffers), canary=is_canary)
                        report.append({"shape": [rows, width], "mode": mode, "changed_input": is_canary, **checks})
    return report


def check_fixture(torch):
    inputs = fixture(torch, 1, 4096)
    rounded, direct, native = references(*inputs)
    direct_result = check_outputs(torch, inputs, (direct.half(), rounded, inputs[2]), canary=True)
    native_result = check_outputs(torch, inputs, (native, rounded, inputs[2]), canary=True)
    x, r, w = inputs
    z = x.float() + r.float()
    unrounded = (z * (z.square().mean(dim=-1, keepdim=True) + EPSILON).rsqrt() * w.float()).half()
    same_after_unrounded_sum = torch.equal(direct.half(), unrounded)
    print(json.dumps({
        "direct_fixture": direct_result, "python_native_fixture": native_result,
        "exact_match_if_only_sum_rounding_removed": same_after_unrounded_sum,
    }, indent=2))
    if (
        not direct_result["rounded_gate"] or direct_result["python_native_gate"]
        or native_result["rounded_gate"] or not native_result["python_native_gate"]
        or same_after_unrounded_sum
    ):
        raise SystemExit("Changed-input fixture no longer distinguishes the two contracts")


def run_cuda_check(torch, check, output):
    if check == "smoke" and (
        not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5)
        or torch.cuda.get_device_name() != "Tesla T4"
    ):
        raise SystemExit("Smoke requires a Tesla T4 (SM75)")
    op, _ = build(torch, output.resolve())
    if check == "smoke":
        report = smoke(torch, op)
        (output / "parity.json").write_text(json.dumps(report, indent=2) + "\n")
        if not all(row["rounded_gate"] for row in report):
            raise SystemExit("Rounded contract failed; see parity.json")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=("source", "fixture", "build", "smoke"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.check == "source":
        print(json.dumps(verify_sources(), indent=2))
        return
    import torch

    if args.check == "fixture":
        check_fixture(torch)
        return
    if args.output is None:
        parser.error("--output must name a fresh build directory")
    run_cuda_check(torch, args.check, args.output)


if __name__ == "__main__":
    main()
