"""BF16 training throughput, peak memory and loss curve for one arm on real WikiText tokens.

    python train_e2e.py OUT.json --arm {stock,ours,liger_norm,liger_full} [--model HuggingFaceTB/SmolLM2-360M]

Arms (same weights, data order and seed):
  stock       Hugging Face Llama as shipped
  ours        fused_rmsnorm_cuda.patch_rms_norm(model)  (RMSNorm + fused residual add)
  liger_norm  Liger-Kernel RMSNorm only (everything else stock)
  liger_full  Liger-Kernel's complete Llama patch (RMSNorm, RoPE, SwiGLU, fused linear cross-entropy) for reference

Weights and AdamW state are BF16 (the dtype the norm kernels run in). Step i trains on token window i, identical
in every arm, so loss curves are directly comparable. Throughput excludes the first --warmup steps.
"""

import argparse
import json
import time
from pathlib import Path

DATA = "Salesforce/wikitext"
DATA_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"


def windows(tokenizer, count, batch, seq):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    path = hf_hub_download(DATA, "wikitext-2-raw-v1/train-00000-of-00001.parquet", repo_type="dataset", revision=DATA_REV)
    text = "\n".join(t for t in pq.read_table(path, columns=["text"]).column("text").to_pylist() if t.strip())
    ids = tokenizer(text, return_tensors="pt").input_ids[0]
    need = count * batch * seq
    if ids.numel() < need:
        raise SystemExit(f"WikiText-2 has {ids.numel()} tokens, need {need}")
    return ids[:need].view(count, batch, seq)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--arm", required=True, choices=("stock", "ours", "liger_norm", "liger_full"))
    p.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M")
    p.add_argument("--revision", default="main")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq", type=int, default=2048)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-5)
    a = p.parse_args()

    import torch
    import transformers
    from huggingface_hub import model_info

    if a.arm.startswith("liger"):
        from liger_kernel.transformers import apply_liger_kernel_to_llama

        if a.arm == "liger_norm":
            apply_liger_kernel_to_llama(rope=False, cross_entropy=False, fused_linear_cross_entropy=False, rms_norm=True,
                                        swiglu=False)
        else:
            apply_liger_kernel_to_llama()
    sha = model_info(a.model, revision=a.revision).sha
    tok = transformers.AutoTokenizer.from_pretrained(a.model, revision=sha)
    data = windows(tok, a.steps, a.batch, a.seq)
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_pretrained(a.model, revision=sha, dtype=torch.bfloat16,
                                                              attn_implementation="sdpa").cuda().train()
    if a.arm == "ours":
        import fused_rmsnorm_cuda as frn

        frn.load_cuda()
        frn.patch_rms_norm(model)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0, fused=True)
    losses = []
    torch.cuda.reset_peak_memory_stats()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(a.steps + 1)]
    wall = None
    for step in range(a.steps):
        if step == a.warmup:
            torch.cuda.synchronize()
            wall = time.perf_counter()
            events[step].record()
        ids = data[step].cuda(non_blocking=True)
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.detach())
    events[a.steps].record()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - wall
    timed_steps = a.steps - a.warmup
    result = {
        "arm": a.arm, "model": a.model, "model_sha": sha, "device": torch.cuda.get_device_name(),
        "torch": torch.__version__, "transformers": transformers.__version__, "dtype": "bfloat16 weights + AdamW state",
        "batch": a.batch, "seq": a.seq, "steps": a.steps, "warmup": a.warmup, "lr": a.lr,
        "tokens_per_step": a.batch * a.seq,
        "tokens_per_sec": timed_steps * a.batch * a.seq / elapsed,
        "step_ms_event": events[a.warmup].elapsed_time(events[a.steps]) / timed_steps,
        "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mb": torch.cuda.max_memory_reserved() / 2**20,
        "losses": [t.item() for t in losses],
        "patched_norm_forwards": sum(1 for m in model.modules() if "RMSNorm" in type(m).__name__ and
                                     getattr(m.forward, "__func__", None) is not type(m).forward),
    }
    import fused_rmsnorm_cuda as _frn
    import hashlib

    result["package"] = {"path": _frn.__file__, "kernels_cu_sha256": hashlib.sha256(
        Path(_frn.__file__).with_name("kernels.cu").read_bytes()).hexdigest()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1))
    print({k: v for k, v in result.items() if k != "losses"}, "loss0/last", result["losses"][0], result["losses"][-1])


if __name__ == "__main__":
    main()
