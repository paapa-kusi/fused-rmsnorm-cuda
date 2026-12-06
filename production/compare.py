"""Preflight and run a same-L4 FP16 in-place residual-add/RMSNorm comparison."""
import argparse
import hashlib
import importlib.metadata as packages
import json
import math
import os
import pathlib
import platform
import random
import re
import statistics
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent
PROTOCOL = "rmsnorm-l4-fp16-inplace-v1"
VLLM = {
    "version": "0.20.1",
    "source": "https://github.com/vllm-project/vllm/blob/v0.20.1/csrc/layernorm_kernels.cu",
    "source_git_blob": "e617e45dc58b7d90a57efc26492e6da09f7ed348",
    "binding": "https://github.com/vllm-project/vllm/blob/v0.20.1/vllm/_custom_ops.py",
    "binding_git_blob": "3d5fbd18d6e8bb2e7f45ac32395917f94eb6a7aa",
    "runtime_operator": "torch.ops._C.fused_add_rms_norm.default",
}
GEOMETRIES = (
    ("qwen2.5-7b", 3584, 1e-6, "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json"),
    ("mistral-7b-v0.3", 4096, 1e-5, "https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3/blob/main/config.json"),
)
ROWS = ((1,"decode"), (16,"decode"), (64,"decode"), (256,"prefill"), (1024,"prefill"))
MODES = ("eager", "graph")
METHODS = ("custom_split", "custom_fused", "torch_composed", "vllm_cuda")
SEED, SLOTS, WARMUPS, ROUNDS = 2027, 8, 4, 20
ATOL, RTOL = 2e-3, 2e-3


def shapes():
    return [{"model": m, "width": w, "epsilon": e, "reference": url,
             "rows": rows, "proxy": label} for m,w,e,url in GEOMETRIES for rows,label in ROWS]


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan():
    return {"protocol": PROTOCOL, "required_device": ["NVIDIA L4", [8, 9]], "dtype": "float16",
            "compiler_flags": ["-O3", "sm_89"], "contract": "x <- norm(fp16(x+r)); r <- fp16(x+r); both mutate",
            "modes": MODES, "methods": METHODS, "matrix": shapes(), "vllm": VLLM,
            "seed": SEED, "slots_per_batch": SLOTS, "warmups": WARMUPS, "rounds": ROUNDS,
            "tolerance": {"atol": ATOL, "rtol": RTOL}, "timing": "device events, no reset or capture in window",
            "source_sha256": {name: fingerprint(ROOT/name) for name in ("compare.py","kernel.cu")}}


def command(args):
    return subprocess.run(args, text=True, capture_output=True, check=True, timeout=15).stdout.strip()


def extension_nvcc(cuda_home, torch_cuda, run=None):
    """Validate the exact nvcc torch.utils.cpp_extension will use: CUDA_HOME/bin/nvcc."""
    run = run or command
    if not cuda_home:
        raise ValueError("torch.utils.cpp_extension.CUDA_HOME is unset; extension nvcc is unknown.")
    nvcc = pathlib.Path(cuda_home)/"bin"/"nvcc"
    if not nvcc.is_file() or not os.access(nvcc, os.X_OK):
        raise ValueError(f"Extension nvcc is missing or not executable: {nvcc}")
    version = run([str(nvcc), "--version"])
    found = re.search(r"release (\d+)\.(\d+)", version)
    expected = re.match(r"(\d+)\.(\d+)", str(torch_cuda or ""))
    if not found or not expected or found.groups() != expected.groups():
        raise ValueError(f"Extension nvcc {nvcc} CUDA {'.'.join(found.groups()) if found else 'unknown'} "
                         f"does not match torch.version.cuda {torch_cuda}.")
    if "sm_89" not in run([str(nvcc), "--list-gpu-code"]).split():
        raise ValueError(f"Extension nvcc {nvcc} cannot target sm_89.")
    return {"nvcc_path": str(nvcc), "nvcc": version}


def runtime(torch):
    from torch.utils.cpp_extension import CUDA_HOME
    if packages.version("vllm") != VLLM["version"]:
        raise ValueError(f"Expected pinned vLLM {VLLM['version']}; provision explicitly before running.")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Expected exactly one visible GPU.")
    name, capability = torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)
    if name != "NVIDIA L4" or capability != (8, 9):
        raise ValueError(f"Expected NVIDIA L4 sm_89; got {name} {capability}.")
    toolchain = extension_nvcc(CUDA_HOME, torch.version.cuda)
    return {"name": name, "capability": capability, "torch": torch.__version__,
            "torch_cuda": torch.version.cuda, "vllm": packages.version("vllm"),
            **toolchain,
            "gpu_record": command(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]),
            "python": platform.python_version(), "platform": platform.platform(),
            "ninja": packages.version("ninja")}


def parity_record(x, y, *, case, method, mode):
    abs_error = (x.float()-y.float()).abs()
    max_abs = abs_error.max().item()
    max_tolerance_fraction = (abs_error / (ATOL + RTOL*y.float().abs())).max().item()
    return {"case":case,"method":method,"mode":mode,"max_abs":max_abs,
            "max_tolerance_fraction":max_tolerance_fraction,"residual_exact":True}


def order(case, mode, round_index):
    result = list(METHODS)
    random.Random(f"{SEED}:{case}:{mode}:{round_index}").shuffle(result)
    return result


def summarize(records):
    result = {}
    for row in records:
        case, mode, method = (row[key] for key in ("case","mode","method"))
        result.setdefault((case, mode, method), []).append(row["us_per_call"])
    return [{"case": case,"mode": mode,"method": method,"median_us": statistics.median(values),
             "min_us": min(values), "max_us": max(values),"batches": len(values)}
            for (case,mode,method), values in sorted(result.items())]


def validate_records(records):
    expected = {(i,mode,r,pos,m) for i in range(len(shapes())) for mode in MODES
                for r in range(ROUNDS) for pos,m in enumerate(order(i,mode,r))}
    for record in records:
        key = tuple(record[k] for k in ("case", "mode", "round", "order", "method"))
        if key not in expected:
            raise ValueError(f"Unexpected or repeated sample: {key}")
        expected.remove(key)
        if not math.isfinite(record["us_per_call"]) or record["us_per_call"] <= 0:
            raise ValueError("Nonpositive or nonfinite latency")
    if expected:
        raise ValueError(f"Missing {len(expected)} required samples")


def native_operator(torch):
    from vllm import _custom_ops  # noqa: F401 - import registers the operator
    if not torch._C._dispatch_has_kernel_for_dispatch_key("_C::fused_add_rms_norm", "CUDA"):
        raise ValueError("Pinned vLLM CUDA dispatch entry is unavailable.")
    return torch.ops._C.fused_add_rms_norm.default


def paired_comparison(records):
    grouped = {}
    for item in records:
        key = tuple(item[field] for field in ("case", "mode", "round"))
        grouped.setdefault(key, {})[item["method"]] = item["us_per_call"]
    results = {}
    for (case,mode,_), batch in sorted(grouped.items()):
        base = batch["vllm_cuda"]
        for method in METHODS:
            if method == "vllm_cuda":
                continue
            results.setdefault((case,mode,method), []).append(base/batch[method])
    return [{"case": case, "mode": mode, "method": method,
             "median_vllm_over_method": statistics.median(ratios),
             "batches_faster_than_vllm": sum(ratio > 1 for ratio in ratios),
             "batches": len(ratios)}
            for (case,mode,method),ratios in sorted(results.items())]


def benchmark():
    import torch
    from torch.utils.cpp_extension import load
    hardware = runtime(torch)
    op = native_operator(torch)
    custom = load(name="portfolio_residual_rms_fp16_" + fingerprint(ROOT/"kernel.cu")[:12],
                  sources=[str(ROOT/"kernel.cu")], extra_cuda_cflags=["-O3","-gencode=arch=compute_89,code=sm_89"])

    def torch_composed(x, r, w, eps):
        r.add_(x)
        values = r.float()
        values = values * torch.rsqrt((values*values).mean(-1,keepdim=True) + eps) * w.float()
        x.copy_(values)

    methods = {"custom_split":lambda x,r,w,e: custom.run(x,r,w,e,False),
               "custom_fused":lambda x,r,w,e: custom.run(x,r,w,e,True),
               "torch_composed":torch_composed, "vllm_cuda":op}
    records, parity = [], []
    with torch.inference_mode():
        for index, shape in enumerate(shapes()):
            rows,width,eps = (shape[k] for k in ("rows","width","epsilon"))
            generator = torch.Generator(device="cuda").manual_seed(SEED + index)
            x_src = torch.randn((SLOTS,rows,width), device="cuda",generator=generator,dtype=torch.float16)
            r_src = torch.randn(x_src.shape, device="cuda", generator=generator, dtype=torch.float16)
            weight = 1 + 0.15 * torch.randn((width,),device="cuda",generator=generator,dtype=torch.float16)
            x, r = torch.empty_like(x_src), torch.empty_like(r_src)
            xs, rs = x.unbind(), r.unbind()

            def reset():
                x.copy_(x_src)
                r.copy_(r_src)
                torch.cuda.synchronize()

            def run_ring(fn):
                for slot in range(SLOTS):
                    fn(xs[slot],rs[slot],weight,eps)

            def oracle():
                z = (x_src.double()+r_src.double()).half()
                v = z.double()
                y = (v * torch.rsqrt((v*v).mean(-1,keepdim=True)+eps) * weight.double()).half()
                return z,y

            # The timed buffers must traverse the same known values every time.
            z,y = oracle()
            graphs = {}
            for method,fn in methods.items():
                reset()
                run_ring(fn)
                torch.testing.assert_close(r,z,rtol=0,atol=0)
                torch.testing.assert_close(x,y,rtol=RTOL,atol=ATOL)
                parity.append(parity_record(x,y,case=index,method=method,mode="eager"))
                for _ in range(WARMUPS):
                    reset()
                    run_ring(fn)
                    torch.cuda.synchronize()
                reset()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    run_ring(fn)
                graphs[method] = graph
                reset()
                graph.replay()
                torch.testing.assert_close(r,z,rtol=0,atol=0)
                torch.testing.assert_close(x,y,rtol=RTOL,atol=ATOL)
                parity.append(parity_record(x,y,case=index,method=method,mode="graph"))

            # No CUDA-event timings for a shape until all candidate outputs pass.
            for mode in MODES:
                for round_index in range(ROUNDS):
                    for position, method in enumerate(order(index,mode,round_index)):
                        reset()
                        begin,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        begin.record()
                        if mode == "eager":
                            run_ring(methods[method])
                        else:
                            graphs[method].replay()
                        end.record()
                        end.synchronize()
                        records.append({"case":index,"mode":mode,"round":round_index,"order":position,
                                        "method":method,"us_per_call":begin.elapsed_time(end)*1000/SLOTS})
    validate_records(records)
    return {"status":"completed","plan":plan(),"hardware":hardware,"parity":parity,
            "records":records,"summary":summarize(records),"versus_vllm":paired_comparison(records),
            "limitations":["One process, one GPU; batches not independent serving requests.",
                           "PyTorch composed baseline includes its operator temporaries.",
                           "One working-set/cache policy; no end-to-end latency or DRAM claims."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--print-plan", action="store_true")
    group.add_argument("--run", action="store_true")
    group.add_argument("--check-runtime", action="store_true")
    parser.add_argument("--output", type=pathlib.Path)
    args = parser.parse_args()
    if args.output and not args.run:
        parser.error("--output is only for --run")
    if args.output and args.output.exists():
        parser.error("refusing to overwrite an existing report")
    if args.check_runtime:
        import torch
        report = runtime(torch)
        report["operator_schema"] = str(native_operator(torch)._schema)
    else:
        report = plan() if args.print_plan else benchmark()
    encoded = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x",encoding="utf-8") as file:
            file.write(encoded+"\n")
    else:
        print(encoded)


if __name__ == "__main__":
    main()
