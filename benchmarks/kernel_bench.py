"""Time the installed wheel's fused residual-add + RMSNorm against PyTorch eager, torch.compile, Liger and vLLM.

Inputs are seeded random activations of real LLM hidden sizes (kernel time does not depend on values); every
method is checked against an FP64 oracle before timing. Methods run interleaved in random order, eager and as
CUDA graph replays, with a cache-eviction pass before each timed call. Run outside the source checkout against
the installed wheel. Output: runtime.json, timings.csv, summary.csv.
"""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import shutil
import subprocess
import sys
from pathlib import Path
from random import Random
from statistics import median

EPS = 1e-6
HIDDEN = (1024, 2048, 4096, 5120, 8192)


def build_methods(torch, rms, workdir, arch):
    from liger_kernel.ops.rms_norm import LigerRMSNormFunction

    def stock(x, r, w):  # Hugging Face LlamaRMSNorm applied to the residual sum
        s = x + r
        h = s.to(torch.float32)
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + EPS)
        return w * h.to(s.dtype), s

    def liger(x, r, w):
        s = x + r
        return LigerRMSNormFunction.apply(s, w, EPS, 0.0, "llama", False), s

    methods = {"ours": rms.add_rms_norm, "torch_eager": stock, "torch_compile": torch.compile(stock, fullgraph=True),
               "liger": liger}
    inplace = {"ours_inplace": rms.add_rms_norm_}
    if shutil.which("nvcc"):
        sys.path.append(str(Path(__file__).resolve().parents[1]))  # after site-packages: the wheel keeps priority
        from benchmarks.third_party.vllm_rmsnorm.check import build

        version = subprocess.check_output(["nvcc", "--version"], text=True)
        vllm, identity = build(torch, workdir / "vllm-build", {"nvcc": shutil.which("nvcc"), "nvcc_version": version},
                               arch=arch)
        (workdir / "vllm.json").write_text(json.dumps(identity, indent=2))
        inplace["vllm"] = vllm
    return methods, inplace


def oracle(x, r, w, torch):
    s = x + r
    f = s.double()
    return (f * (f.square().mean(-1, keepdim=True) + EPS).rsqrt() * w.double()).to(x.dtype), s


def check(torch, name, y, s, expect, dtype):
    tol = 0.02 if dtype == torch.bfloat16 else 0.004
    torch.testing.assert_close(y, expect[0], atol=tol, rtol=tol, msg=lambda m: f"{name}: {m}")
    torch.testing.assert_close(s, expect[1], atol=0, rtol=0, msg=lambda m: f"{name}: {m}")


def capture(torch, fn, args):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn(*args)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn(*args)
    return graph, out


def bench_shape(torch, methods, inplace, rows, hidden, dtype, rounds, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, hidden, device="cuda", dtype=dtype, generator=g)
    r = torch.randn(rows, hidden, device="cuda", dtype=dtype, generator=g)
    w = (torch.rand(hidden, device="cuda", dtype=dtype, generator=g) + 0.5)
    expect = oracle(x, r, w, torch)
    runners, graphs = {}, {}
    for name, fn in methods.items():
        y, s = fn(x, r, w)
        check(torch, name, y, s, expect, dtype)
        runners[name] = lambda fn=fn: fn(x, r, w)
        graphs[name] = capture(torch, fn, (x, r, w))
    for name, fn in inplace.items():  # in-place ops get private buffers: they overwrite their inputs every call
        xc, rc = x.clone(), r.clone()
        fn(xc, rc, w, EPS)
        check(torch, name, xc, rc, expect, dtype)
        xp, rp = x.clone(), r.clone()
        runners[name] = lambda fn=fn, xp=xp, rp=rp: fn(xp, rp, w, EPS)
        graphs[name] = capture(torch, lambda a, b, c, fn=fn: fn(a, b, c, EPS), (xp, rp, w))
    for name, (graph, out) in graphs.items():  # replay output must equal the oracle too (fresh inputs)
        if name in inplace:
            continue
        graph.replay()
        check(torch, name + "(graph)", out[0], out[1], expect, dtype)
    evict = torch.zeros(192 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    rand = Random(27193 + hidden)
    names = list(runners)
    for mode in ("eager", "graph"):
        for rnd in range(rounds):
            rand.shuffle(names)
            for pos, name in enumerate(names):
                evict.add_(1)
                begin.record()
                if mode == "eager":
                    runners[name]()
                else:
                    graphs[name][0].replay()
                end.record()
                end.synchronize()
                yield {"hidden": hidden, "rows": rows, "mode": mode, "round": rnd, "pos": pos, "method": name,
                       "us": begin.elapsed_time(end) * 1000}
    del evict, x, r, graphs
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--dtype", choices=("float16", "bfloat16"), default="bfloat16")
    p.add_argument("--rows", type=int, default=8192)
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--hidden", type=int, nargs="*", default=HIDDEN)
    p.add_argument("--allow-checkout", action="store_true", help="debug only: skip the installed-wheel check")
    a = p.parse_args()

    import torch
    import fused_rmsnorm_cuda as rms

    cap = torch.cuda.get_device_capability()
    module = Path(rms.__file__).resolve()
    if not a.allow_checkout:
        installed = importlib.metadata.distribution("fused-rmsnorm-cuda").locate_file("fused_rmsnorm_cuda/__init__.py")
        if module != Path(installed).resolve():
            sys.exit("Run against the installed wheel (pip install .), not the source checkout")
    a.out.mkdir(parents=True)
    rms.load_cuda()
    dtype = getattr(torch, a.dtype)
    info = {"device": torch.cuda.get_device_name(), "capability": cap, "torch": torch.__version__,
            "cuda": torch.version.cuda, "dtype": a.dtype, "rows": a.rows, "rounds": a.rounds, "inputs": "seeded random",
            "package_sha256": hashlib.sha256(module.read_bytes()).hexdigest(),
            "kernels_cu_sha256": hashlib.sha256(module.with_name("kernels.cu").read_bytes()).hexdigest()}
    (a.out / "runtime.json").write_text(json.dumps(info, indent=2))
    rows = []
    with torch.inference_mode():
        methods, inplace = build_methods(torch, rms, a.out, f"{cap[0]}{cap[1]}")
        for hidden in a.hidden:
            rows += list(bench_shape(torch, methods, inplace, a.rows, hidden, dtype, a.rounds, seed=hidden))
    with (a.out / "timings.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bytes_per = torch.tensor([], dtype=dtype).element_size()
    summary = []
    for hidden in a.hidden:
        for mode in ("eager", "graph"):
            for name in sorted({r["method"] for r in rows}):
                us = sorted(r["us"] for r in rows if r["hidden"] == hidden and r["mode"] == mode and r["method"] == name)
                med = median(us)
                summary.append({"hidden": hidden, "mode": mode, "method": name, "p50_us": round(med, 2),
                                "p95_us": round(us[int(len(us) * 0.95)], 2),
                                "gbps": round(4 * a.rows * hidden * bytes_per / (med * 1e3), 1)})
    with (a.out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
