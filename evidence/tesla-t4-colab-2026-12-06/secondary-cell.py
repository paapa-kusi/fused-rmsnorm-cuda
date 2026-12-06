import json
import os
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

assert torch.cuda.get_device_name() == "Tesla T4"
sys.path.insert(0, "/content")
from training import forward, load_cuda_training
from bench_roofline import CANARY, canary_expected, custom_arms

out = Path("/content/rmsnorm-t4-result")
os.environ["TORCH_CUDA_ARCH_LIST"] = "7.5"
device = "cuda"
eps = 1e-5

def timed_pairs(arms, output):
    order = random.Random(27193)
    for _ in range(20):
        for arm in arms.values():
            arm()
    torch.cuda.synchronize()
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with output.open("x") as stream:
        for index in range(120):
            keys = list(arms)
            order.shuffle(keys)
            for key in keys:
                begin.record()
                for _ in range(8):
                    arms[key]()
                end.record()
                end.synchronize()
                value = begin.elapsed_time(end) * 125
                assert value > 0
                stream.write(json.dumps(dict(round=index, arm=key, order=keys, event_us=value)) + "\n")

def backward():
    torch.manual_seed(27193)
    build = out / "training-build"
    build.mkdir()
    load_cuda_training(str(build))
    x, r = (torch.randn((128,4096), device=device, requires_grad=True) for _ in range(2))
    w = torch.randn(4096, device=device, requires_grad=True)
    x_sum = x + r
    reference = F.rms_norm(x_sum, (4096,), weight=w, eps=eps), x_sum
    custom = forward(x, r, w, eps)
    upstream = tuple(torch.randn_like(t) for t in reference)
    arms = {name: (lambda result=result: torch.autograd.grad(result, (x,r,w), upstream, retain_graph=True))
            for name,result in (("pytorch_eager", reference), ("custom_training", custom))}
    for actual, expected in zip(custom, reference):
        torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
    errors = {}
    for name, actual, expected in zip(("dx", "dr", "dgamma"), arms["custom_training"](), arms["pytorch_eager"]()):
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        errors[name] = (actual - expected).abs().max().item()
    (out / "backward-parity.json").write_text(json.dumps(errors) + "\n")
    timed_pairs(arms, out / "backward-timings.jsonl")
    print("BACKWARD_PARITY_AND_TIMING_PASS", flush=True)

def decoder():
    torch.manual_seed(27194)
    candidate = custom_arms(out)["candidate_vector"]
    dtype = torch.float16
    hidden, heads, context, intermediate = 4096, 32, 128, 11008
    def rand(*shape):
        return torch.randn(shape, device=device, dtype=dtype)
    def matrix(o, i):
        return rand(o, i) * (i ** -0.5)
    x, r, w = rand(1, hidden), rand(1, hidden), rand(hidden)
    weight_qkv = matrix(3 * hidden, hidden)
    weight_o = matrix(hidden, hidden)
    weight_gate = matrix(intermediate, hidden)
    weight_up = matrix(intermediate, hidden)
    weight_down = matrix(hidden, intermediate)
    k, v = rand(1, heads, context - 1, hidden // heads), rand(1, heads, context - 1, hidden // heads)
    rope_angles = (context - 1) * (10000 ** (-torch.arange(0, hidden // heads, 2, device=device) / (hidden // heads)))
    cos, sin = rope_angles.cos().half(), rope_angles.sin().half()
    def apply_rope(z):
        real, imag = z[..., ::2], z[..., 1::2]
        return torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1).flatten(-2)
    def block(norm):
        xx, rr = x.clone(), r.clone()
        norm(xx, rr)
        q, kk, vv = (t.reshape(1, heads, 1, hidden // heads) for t in F.linear(xx, weight_qkv).chunk(3, dim=-1))
        q, kk = apply_rope(q), apply_rope(kk)
        a = F.scaled_dot_product_attention(q, torch.cat((k, kk), dim=-2), torch.cat((v, vv), dim=-2))
        xx = F.linear(a.reshape(1,hidden), weight_o)
        norm(xx, rr)
        y = F.linear(F.silu(F.linear(xx, weight_gate)) * F.linear(xx, weight_up), weight_down)
        return y + rr
    def eager(x, r):
        r.add_(x)
        x.copy_(F.rms_norm(r, (hidden,), weight=w, eps=eps))
    def packed(x, r):
        candidate(x, r, w)
    with torch.inference_mode():
        actual, expected = block(packed), block(eager)
        torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.01)
        error = (actual.float() - expected.float()).abs().max().item()
        (out / "decoder-parity.json").write_text(json.dumps({"max_abs": error}) + "\n")
        timed_pairs({"pytorch_eager": lambda: block(eager), "custom_vector": lambda: block(packed)},
                    out / "decoder-timings.jsonl")
    print("DECODER_PARITY_AND_TIMING_PASS", flush=True)

def rounding_diagnostic():
    def norm(x, r, w):
        r.add_(x)
        x.copy_(F.rms_norm(r, (4096,), weight=w, eps=eps))
    results = {"expected": canary_expected()}
    with torch.inference_mode():
        for label, arm in (("pytorch_eager", norm), ("torch_compile", torch.compile(norm, fullgraph=True))):
            x, r, w = (torch.tensor(t, dtype=torch.float16, device=device).repeat(1024) for t in CANARY)
            x, r = x.reshape(1, 4096), r.reshape(1,4096)
            arm(x, r, w)
            results[label] = {"x": x[0,:4].tolist(), "r": r[0,:4].tolist()}
    (out / "rounding-diagnostic.json").write_text(json.dumps(results) + "\n")
    print("ROUNDING_DIAGNOSTIC_CAPTURED", flush=True)

for f in (rounding_diagnostic, backward, decoder):
    try:
        f()
    except Exception:
        import traceback
        traceback.print_exc()
