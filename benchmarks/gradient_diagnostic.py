"""Where does BF16 RMSNorm gradient error come from in a real model, and is the fused kernel part of it?

Part 1 (kernel isolation). Run the patched BF16 SmolLM2 on a real WikiText batch and capture, at every fused norm,
the exact inputs and the incoming gradients. Re-run just that norm three ways on those identical tensors and
measure each against an FP64 evaluation of the same function:
    fused    fused_rmsnorm_cuda forward + backward
    stock    the Hugging Face BF16 expression under PyTorch autograd (the control)
Errors are in BF16 ULPs of the FP64 value, for dX (+ residual gradient) and dgamma, with the worst element's layer,
index and all three values.

Part 2 (whole model). Same weights and several different real batches through stock BF16, patched BF16 and an
FP64 model holding the same BF16 values; norm-weight gradient error vs the FP64 model, counted with one yardstick
for both arms (an element fails if its error exceeds 4x the RMS error of the stock arm over that group).

Writes diagnostic.json and prints the headline counts.
"""

import argparse
import json
from pathlib import Path

MODEL = "HuggingFaceTB/SmolLM2-135M"
MODEL_REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
DATA = "Salesforce/wikitext"
DATA_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
EPS = 1e-5


def real_tokens(tokenizer, count):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    path = hf_hub_download(DATA, "wikitext-2-raw-v1/train-00000-of-00001.parquet", repo_type="dataset", revision=DATA_REV)
    text = "\n".join(t for t in pq.read_table(path, columns=["text"]).column("text").to_pylist() if t.strip())
    return tokenizer(text[: count * 8], return_tensors="pt").input_ids[0, :count]


def ulps(torch, error, truth):
    """|error| in units of the BF16 spacing at |truth| (7 explicit mantissa bits)."""
    spacing = 2.0 ** (torch.floor(torch.log2(truth.abs().clamp_min(1e-30))) - 7)
    return error.abs() / spacing


def hf_norm(torch, s, w, eps):
    h = s.to(torch.float32)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return w * h.to(s.dtype)


def analytic_truth(torch, x, res, w, dy, dso, eps):
    """FP64 gradient of y = w * s / rms(s) at the BF16 sum s the model actually computed (so dX and dgamma carry
    no forward-rounding difference), plus the gradient flowing into s from the residual stream."""
    s = (x + res if res is not None else x).double()  # BF16 add, then exact upcast
    inv = (s.pow(2).mean(-1, keepdim=True) + eps).rsqrt()
    n, g = s * inv, dy.double()
    wdy = g * w.double()
    ds = inv * (wdy - n * (n * wdy).mean(-1, keepdim=True))
    if dso is not None:
        ds = ds + dso.double()
    return ds, (g * n).sum(0)


def isolate(torch, frn, records, eps):
    """records: list of dict(name, x, residual|None, weight, dy, ds_out|None) captured from the real model."""
    out = []
    for rec in records:
        x, res, w, dy, dso = rec["x"], rec["residual"], rec["weight"], rec["dy"], rec["ds_out"]
        results = {}

        def grads(fn, dtype):
            a = [t.detach().to(dtype).requires_grad_() for t in (x, res if res is not None else x, w)]
            s = a[0] + a[1] if res is not None else a[0]
            y = fn(a, s)
            seeds = [dy.to(dtype)] + ([dso.to(dtype)] if dso is not None else [])
            outputs = [y] + ([s] if dso is not None else [])
            torch.autograd.backward(outputs, seeds)
            return (a[0].grad if res is None else a[0].grad), a[2].grad

        if res is not None:
            fused_fn = lambda a, s: frn.add_rms_norm(a[0], a[1], a[2], eps)[0]
        else:
            fused_fn = lambda a, s: frn.rms_norm(a[0], a[2], eps)
        results["truth"] = analytic_truth(torch, x, res, w, dy, dso, eps)
        results["stock"] = grads(lambda a, s: hf_norm(torch, s, a[2], eps), torch.bfloat16)
        # fused: y/s come from the fused op, so build seeds against its own outputs
        a = [t.detach().clone().requires_grad_() for t in (x, res if res is not None else x, w)]
        if res is not None:
            y, s = frn.add_rms_norm(a[0], a[1], a[2], eps)
            torch.autograd.backward([y] + ([s] if dso is not None else []), [dy] + ([dso] if dso is not None else []))
        else:
            y = frn.rms_norm(a[0], a[2], eps)
            torch.autograd.backward([y], [dy])
        results["fused"] = (a[0].grad, a[2].grad)
        out.append((rec["name"], results))
    return out


def summarize(torch, isolated):
    """Per tensor: an element fails if its error exceeds 1 BF16 ULP of the FP64 value plus 2^-10 of the tensor RMS
    (an allclose-style floor for near-cancelling elements). Same yardstick for the fused and the stock arm."""
    out = {kind: {arm: {"failing": 0, "elements": 0, "worst_err_over_bound": 0.0} for arm in ("fused", "stock")}
           for kind in ("dx", "dgamma")}
    for name, r in isolated:
        for kind, k in (("dx", 0), ("dgamma", 1)):
            t = r["truth"][k].double().flatten()
            bound = 2.0 ** (torch.floor(torch.log2(t.abs().clamp_min(1e-30))) - 7) + t.pow(2).mean().sqrt() * 2.0 ** -10
            ratio = {arm: (r[arm][k].double().flatten() - t).abs() / bound for arm in ("fused", "stock")}
            for arm, m in ratio.items():
                cell = out[kind][arm]
                cell["failing"] += int((m > 1).sum())
                cell["elements"] += t.numel()
                cell["worst_err_over_bound"] = max(cell["worst_err_over_bound"], m.max().item())
            i = int(ratio["fused"].argmax())
            key = f"worst_{kind}"
            if key not in out or out[key]["fused_err_over_bound"] < ratio["fused"][i].item():
                out[key] = {"norm": name, "index": i, "fp64": t[i].item(), "stock_bf16": r["stock"][k].flatten()[i].item(),
                            "fused_bf16": r["fused"][k].flatten()[i].item(),
                            "fused_err_over_bound": ratio["fused"][i].item(), "stock_err_over_bound": ratio["stock"][i].item()}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--revision", default=MODEL_REV)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seq", type=int, default=512)
    p.add_argument("--batches", type=int, default=8, help="distinct real batches for the whole-model comparison")
    a = p.parse_args()

    import torch
    import transformers
    import fused_rmsnorm_cuda as frn

    frn.load_cuda()
    tok = transformers.AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    ids = real_tokens(tok, a.batch * a.seq).view(a.batch, a.seq).cuda()
    load = lambda dtype: transformers.AutoModelForCausalLM.from_pretrained(
        a.model, revision=a.revision, dtype=dtype, attn_implementation="sdpa").cuda().train()
    import hashlib

    report = {"model": a.model, "revision": a.revision, "tokens": list(ids.shape), "package": {
        "path": frn.__file__, "kernels_cu_sha256": hashlib.sha256(
            Path(frn.__file__).with_name("kernels.cu").read_bytes()).hexdigest()}}

    # ---- part 1: capture real tensors at each fused norm during one patched-model forward/backward
    records = []
    real_add, real_norm = frn.add_rms_norm, frn.rms_norm

    def capture_add(x, residual, weight, eps=1e-6):
        y, s = real_add(x, residual, weight, eps)
        rec = {"name": f"post_attention_layernorm[{sum(1 for r in records if r['residual'] is not None)}]",
               "x": x.detach().reshape(-1, x.shape[-1]), "residual": residual.detach().reshape(-1, x.shape[-1]),
               "weight": weight.detach(), "dy": None, "ds_out": None}
        records.append(rec)
        y.register_hook(lambda g: rec.__setitem__("dy", g.detach().reshape(-1, g.shape[-1])))
        s.register_hook(lambda g: rec.__setitem__("ds_out", g.detach().reshape(-1, g.shape[-1])))
        return y, s

    def capture_norm(x, weight, eps=1e-6):
        y = real_norm(x, weight, eps)
        rec = {"name": f"rms_norm[{sum(1 for r in records if r['residual'] is None)}]",
               "x": x.detach().reshape(-1, x.shape[-1]), "residual": None, "weight": weight.detach(), "dy": None,
               "ds_out": None}
        records.append(rec)
        y.register_hook(lambda g: rec.__setitem__("dy", g.detach().reshape(-1, g.shape[-1])))
        return y

    fused = load(torch.bfloat16)
    eps = fused.config.rms_norm_eps
    frn.patch_rms_norm(fused)
    frn.add_rms_norm, frn.rms_norm = capture_add, capture_norm
    fused.zero_grad(set_to_none=True)
    fused(input_ids=ids, labels=ids).loss.backward()
    frn.add_rms_norm, frn.rms_norm = real_add, real_norm
    records = [r for r in records if r["dy"] is not None]
    for r in records:
        r["ds_out"] = r["ds_out"] if r["residual"] is not None else None
    iso = isolate(torch, frn, records, eps)
    report["kernel_isolation"] = summarize(torch, iso)
    report["kernel_isolation"]["norm_calls"] = len(records)

    # ---- part 2: whole-model norm-weight gradients against FP64 truth, over several different real batches
    stock, truth = load(torch.bfloat16), load(torch.bfloat16).double()
    all_ids = real_tokens(tok, a.batch * a.seq * a.batches).view(a.batches, a.batch, a.seq).cuda()

    def run(model, batch):
        model.zero_grad(set_to_none=True)
        loss = model(input_ids=batch, labels=batch).loss
        loss.backward()
        return loss.item(), {n: q.grad.detach().double().cpu() for n, q in model.named_parameters() if "norm" in n}

    per_batch = []
    for batch in all_ids:
        (loss_s, g_s), (loss_f, g_f), (loss_t, g_t) = run(stock, batch), run(fused, batch), run(truth, batch)
        row = {"loss": {"stock_bf16": loss_s, "fused_bf16": loss_f, "fp64_truth": loss_t}}
        for group in ("post_attention_layernorm", "input_layernorm", "model.norm"):
            names = [n for n in g_t if group in n and (group != "model.norm" or n == "model.norm.weight")]
            t, s, f = (torch.cat([g[n] for n in names]) for g in (g_t, g_s, g_f))
            sigma = (s - t).pow(2).mean().sqrt()
            row[group] = {
                "elements": t.numel(), "stock_failing_4sigma": int(((s - t).abs() > 4 * sigma).sum()),
                "fused_failing_4sigma": int(((f - t).abs() > 4 * sigma).sum()),
                "rel_l2_stock": (torch.linalg.norm(s - t) / torch.linalg.norm(t)).item(),
                "rel_l2_fused": (torch.linalg.norm(f - t) / torch.linalg.norm(t)).item()}
        per_batch.append(row)
    report["model_gradients_per_batch"] = per_batch
    mean = lambda g, k: sum(r[g][k] for r in per_batch) / len(per_batch)
    report["model_gradients_mean"] = {g: {k: mean(g, k) for k in ("rel_l2_stock", "rel_l2_fused", "stock_failing_4sigma",
                                                                  "fused_failing_4sigma")}
                                      for g in ("post_attention_layernorm", "input_layernorm", "model.norm")}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
