"""Norm-weight gradient accuracy of a real BF16 SmolLM2 model: stock PyTorch vs the installed wheel.

The same BF16-rounded weights and the same real WikiText batch run through (a) a stock BF16 Hugging Face model,
(b) the model patched with fused_rmsnorm_cuda.patch_rms_norm, and (c) an FP64 copy holding those exact BF16 values,
which is the ground truth. Each arm's norm-weight gradient error is measured against (c), not against the other
BF16 arm: two BF16 gradients can legitimately differ by far more than either differs from the truth.

Writes diagnostic.json with per-tensor errors, the worst elements (layer, index, all values, error in BF16 ULPs)
and the pass/fail counts, and prints a summary.
"""

import argparse
import json
import math
from pathlib import Path

MODEL = "HuggingFaceTB/SmolLM2-135M"
MODEL_REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
DATA = "Salesforce/wikitext"
DATA_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"


def real_tokens(tokenizer, count):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    path = hf_hub_download(DATA, "wikitext-2-raw-v1/train-00000-of-00001.parquet", repo_type="dataset", revision=DATA_REV)
    text = "\n".join(t for t in pq.read_table(path, columns=["text"]).column("text").to_pylist() if t.strip())
    return tokenizer(text[: count * 8], return_tensors="pt").input_ids[0, :count]


def bf16_ulp(torch, value):
    """Spacing of BF16 numbers around |value| (7 explicit mantissa bits)."""
    exponent = torch.floor(torch.log2(value.abs().clamp_min(1e-30)))
    return 2.0 ** (exponent - 7)


def norm_grads(model):
    return {n: p.grad.detach().double().cpu() for n, p in model.named_parameters() if "norm" in n and p.grad is not None}


def run_arm(torch, model, ids):
    model.zero_grad(set_to_none=True)
    out = model(input_ids=ids, labels=ids)
    out.loss.backward()
    return out.loss.item(), norm_grads(model)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--revision", default=MODEL_REV)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seq", type=int, default=512)
    a = p.parse_args()

    import torch
    import transformers
    import fused_rmsnorm_cuda as frn

    frn.load_cuda()
    tok = transformers.AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    ids = real_tokens(tok, a.batch * a.seq).view(a.batch, a.seq).cuda()
    load = lambda dtype: transformers.AutoModelForCausalLM.from_pretrained(
        a.model, revision=a.revision, dtype=dtype, attn_implementation="sdpa").cuda().train()
    stock = load(torch.bfloat16)
    fused = frn.patch_rms_norm(load(torch.bfloat16))
    truth = load(torch.bfloat16).double()  # exact BF16 weight values held in FP64
    if truth.config.model_type != "llama":
        raise SystemExit("diagnostic expects a Llama-architecture model")
    loss_s, g_stock = run_arm(torch, stock, ids)
    loss_f, g_fused = run_arm(torch, fused, ids)
    loss_t, g_truth = run_arm(torch, truth, ids)

    report = {"model": a.model, "revision": a.revision, "tokens": list(ids.shape), "loss": {
        "stock_bf16": loss_s, "fused_bf16": loss_f, "fp64_truth": loss_t}, "groups": {}, "worst": []}
    elems = []
    for group in ("post_attention_layernorm", "input_layernorm", "model.norm"):
        names = [n for n in g_truth if group in n and (group != "model.norm" or n == "model.norm.weight")]
        t = torch.cat([g_truth[n] for n in names])
        s = torch.cat([g_stock[n] for n in names])
        f = torch.cat([g_fused[n] for n in names])
        es, ef = (s - t).abs(), (f - t).abs()
        ulp = bf16_ulp(torch, t)
        # an element fails if the fused gradient is more than 2 stock-BF16 errors (or 1 BF16 ULP of the truth)
        # away from the FP64 truth, whichever is larger
        bound = torch.maximum(2 * es, ulp)
        failing = int((ef > bound).sum())
        stock_failing = int((es > torch.maximum(2 * ef, ulp)).sum())
        report["groups"][group] = {
            "elements": t.numel(), "fused_failing": failing, "stock_failing_vs_fused_bound": stock_failing,
            "rel_l2_stock": (torch.linalg.norm(s - t) / torch.linalg.norm(t)).item(),
            "rel_l2_fused": (torch.linalg.norm(f - t) / torch.linalg.norm(t)).item(),
            "max_abs_err_stock": es.max().item(), "max_abs_err_fused": ef.max().item(),
            "fused_closer_fraction": (ef <= es).double().mean().item()}
        offset = 0
        for n in names:
            size = g_truth[n].numel()
            for j in range(size):
                elems.append((ef[offset + j].item() / max(es[offset + j].item(), ulp[offset + j].item()), n, j,
                              t[offset + j].item(), s[offset + j].item(), f[offset + j].item(),
                              (ef[offset + j] / ulp[offset + j]).item(), (es[offset + j] / ulp[offset + j]).item()))
            offset += size
    elems.sort(reverse=True)
    report["worst"] = [{"param": n, "index": j, "fp64_truth": t, "stock_bf16": s, "fused_bf16": f,
                        "fused_err_ulps": fu, "stock_err_ulps": su} for _, n, j, t, s, f, fu, su in elems[:10]]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    total = sum(g["elements"] for g in report["groups"].values())
    failing = sum(g["fused_failing"] for g in report["groups"].values())
    print(f"FUSED FAILING {failing}/{total}")


if __name__ == "__main__":
    main()
