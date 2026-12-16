# Fused residual-add + RMSNorm for PyTorch (CUDA)

BF16/FP16 fused `residual + x → RMSNorm` forward and deterministic backward, registered with `torch.library`
(works under `torch.compile(fullgraph=True)` and CUDA Graphs), plus a one-line Hugging Face patch for Llama/Qwen2. [MIT](LICENSE).

```sh
python -m pip install .          # needs a CUDA PyTorch, the CUDA toolkit and Ninja; JIT-builds kernels.cu
```
```python
import fused_rmsnorm_cuda as f
f.patch_rms_norm(model)          # Llama / Qwen2 (SmolLM2 is Llama): replaces every RMSNorm, fuses the post-attention residual add
y, s = f.add_rms_norm(x, residual, weight, eps)   # y = norm(x + residual) * weight, s = x + residual; f.load_cuda() before graph capture
```

- **Zero BF16 gradient failures in isolated RMSNorm tests** (tensors from one batch per model, against analytic FP64), where the Hugging Face RMSNorm expression under PyTorch BF16 autograd fails 986,005 (SmolLM2-135M) and 812,558 (Qwen2.5-0.5B) norm-input gradient elements. Whole-model gradients are not error-free ([section 1](#1-gradient-correctness-bf16)).
- **Memory-bound:** 88–93 % of peak sustained DRAM throughput on L4; parity with vLLM and `torch.compile`, about 5× faster than the same math in eager PyTorch at widths ≥2048 (BF16).

All numbers are **measured** on one NVIDIA L4 (PyTorch 2.14.1+cu130) with the installed wheel. Raw files: [`evidence/l4-2026-12-11/`](evidence/l4-2026-12-11); `python benchmarks/summarize.py --check` recomputes every table. [Proof page](https://paapa-kusi.github.io/fused-rmsnorm-cuda/).

## 1. Gradient correctness (BF16)

`stock` is the Hugging Face Llama/Qwen2 RMSNorm expression under PyTorch BF16 autograd (not `torch.nn.RMSNorm`). Both arms are compared with an analytic FP64 gradient at the same BF16 inputs (one captured batch per model), same tolerance ([`gradients/`](evidence/l4-2026-12-11/gradients)):

| model | norm-input grad: fused / stock failing | norm-weight grad: fused / stock failing |
|---|---|---|
| SmolLM2-135M | 0 / 986005 of 71,958,528 | 0 / 1847 of 35,136 |
| Qwen2.5-0.5B | 0 / 812558 of 44,957,696 | 0 / 2779 of 43,904 |

That is the norm kernel alone. In the whole model over 8 real WikiText-2 batches, norm-weight gradients are on par with the unpatched Hugging Face BF16 model, not error-free: relative L2 error averages 2–10 % for **both** arms (means within 0.5 points; single batches reach 15 %), and both have outliers beyond 4× stock's RMS error. The reference there is the model converted to double (transformers still computes its norms and loss in FP32).

## 2. Kernel: parity with vLLM and torch.compile (BF16, 8192 rows, median µs of 100 timed calls, eager)

| hidden | torch_eager | torch_compile | liger | vllm | ours | ours_inplace |
|---|---|---|---|---|---|---|
| 1024 | 981 | 297 | 286 | 282 | 292 | 288 |
| 2048 | 2930 | 586 | 658 | 570 | 579 | 565 |
| 4096 | 6025 | 1156 | 1448 | 1132 | 1158 | 1138 |
| 5120 | 7537 | 1454 | 1815 | 1417 | 1447 | 1409 |
| 8192 | 11996 | 2339 | 2886 | 2293 | 2349 | 2295 |

`torch_eager` is the HF Llama RMSNorm expression plus residual add in plain PyTorch ops (not the HF module); `torch_compile` is that function under `torch.compile(fullgraph=True)`. `ours` writes a new output; `vllm` and `ours_inplace` overwrite their input. Source: [`kernel-bf16/`](evidence/l4-2026-12-11/kernel-bf16), [FP16](evidence/l4-2026-12-11/kernel-fp16).

- **Parity** with `torch.compile`, and with vLLM's kernel in place: ahead at 2048 and 5120, tied at 8192, behind 2.2 %
  at 1024 and 0.5 % at 4096. 5.1–5.2× faster than `torch_eager` at 2048–8192 (3.4× at 1024).
- 12–20 % lower latency than a separate residual add followed by Liger's RMSNorm (the `liger` column), **only at widths
  ≥2048** (eager; 11–20 % under graph replay; 2–3 % higher at 1024). At the model level Liger's full patch wins.
- Effective bandwidth (minimum activation traffic over median time) is 229–232 GB/s; separately, Nsight Compute reports 88.0–93.3 % of peak sustained DRAM
  throughput, second BF16 forward launch per width ([`ncu/forward-bf16.csv`](evidence/l4-2026-12-11/ncu/forward-bf16.csv)).

## 3. End-to-end training (SmolLM2-360M, BF16 weights, batch 4 × 2048, 100 steps)

| arm | tokens/s | peak allocated MiB | loss @100 |
|---|---|---|---|
| stock | 9578 | 17079 | 2.2013 |
| stock2 | 9382 | 17079 | 2.2012 |
| ours | 11649 | 15207 | 2.2010 |
| ours2 | 11397 | 15207 | 2.2006 |
| liger_norm | 11548 | 15208 | 2.2005 |
| liger_full | 13103 | 9480 | 2.2011 |

Source: [`train/`](evidence/l4-2026-12-11/train). `patch_rms_norm` gives **+21.5 % tokens/s and 1,872 MiB less peak allocated memory**
vs stock (two runs each; one run per Liger arm). The largest loss gap to stock is 0.0019, the size of run-to-run noise (stock vs stock 0.0017, ours vs ours 0.0020). That ties Liger's norm-only patch.
**Liger's full patch is faster (13.1k tokens/s, 9,480 MiB)** and also replaces RoPE, SwiGLU and the loss; we do not
claim to beat it. One model, one GPU.

## Reproduce

Recorded on an L4 with Python 3.13 and PyTorch 2.14.1+cu130. The pinned Transformers below needs Python 3.11 or later.

```sh
python -m pip install . ninja pytest transformers==5.24.1 huggingface_hub pyarrow liger-kernel   # package and script dependencies
python -m pytest tests          # 13 tests on L4, log in evidence/l4-2026-12-11/tests.txt (CUDA tests skip without a GPU)
python benchmarks/kernel_bench.py OUT --dtype bfloat16   # vLLM baseline builds on SM75 or SM89 GPUs only
python benchmarks/summarize.py --check                   # checks README tables against the archived evidence, not OUT
python benchmarks/gradient_diagnostic.py GRAD.json   # SmolLM2; Qwen adds: --model Qwen/Qwen2.5-0.5B --revision main --batch 2
python benchmarks/train_e2e.py TRAIN.json --arm ours --batch 4 --revision f8027fd0eaeea54caa13c31d31b9fdc459c38b49  # or stock, liger_norm, liger_full
```

**Known gaps.** Kernel and gradient files carry hash `c24f5444…`, the shipped `kernels.cu`; training and profiler captures carry no kernel hash (same source at capture). The Qwen2.5 run records only revision `main`. `__init__.py` has since gained input-shape and CPU in-place checks (no kernel change). `patch_rms_norm` was tested with transformers 5.24.1. The Liger version used was not recorded. Qwen2.5 has no real-model tokens/s. Backward speed is not benchmarked alone. [Colab unit log](evidence/l4-2026-12-11/colab-units.txt).
