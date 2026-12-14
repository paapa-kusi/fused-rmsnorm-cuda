# Fused residual-add + RMSNorm for PyTorch (CUDA)

BF16/FP16 fused `residual + x → RMSNorm` forward and deterministic backward, registered with `torch.library`
(works under `torch.compile(fullgraph=True)` and CUDA Graphs), plus a one-line Hugging Face patch for Llama/Qwen2. [MIT](LICENSE).

```sh
python -m pip install .          # needs a CUDA PyTorch, the CUDA toolkit and Ninja; JIT-builds kernels.cu
```
```python
import fused_rmsnorm_cuda as f
f.patch_rms_norm(model)          # Llama / Qwen2 (SmolLM2 is Llama): fuses every norm and residual add
y, s = f.add_rms_norm(x, residual, weight, eps)   # y = norm(x + residual) * weight, s = x + residual; f.load_cuda() before graph capture
```

All numbers are **measured** on one NVIDIA L4 (PyTorch 2.14.1+cu130) with the installed wheel, 2026-12-11. Raw
files: [`evidence/l4-2026-12-11/`](evidence/l4-2026-12-11). `python benchmarks/summarize.py --check` recomputes every table.

## 1. Gradient correctness (BF16)

The earlier "failing gradient" judged the kernel against PyTorch-BF16 output, which is itself noisy (even an FP32 run
failed 8 weights). Against an analytic FP64 gradient at the same BF16 inputs, same tolerance for both arms
([`gradients/`](evidence/l4-2026-12-11/gradients)):

| model | norm-input grad: fused / stock failing | norm-weight grad: fused / stock failing |
|---|---|---|
| SmolLM2-135M | 0 / 986005 of 71,958,528 | 0 / 1847 of 35,136 |
| Qwen2.5-0.5B | 0 / 812558 of 44,957,696 | 0 / 2779 of 43,904 |

That is the norm kernel alone. In the whole model over 8 real WikiText-2 batches, norm-weight gradients are on par
with stock, not error-free: relative L2 error vs FP64 averages 2–10 % for **both** arms (means within 0.5 points; single batches reach 15 %),
and both have 4σ outliers. That comes from BF16 elsewhere in the model, which no norm kernel can remove.

## 2. Kernel speed (BF16, 8192 rows, median µs of 100 timed calls, eager)

| hidden | torch_eager | torch_compile | liger | vllm | ours | ours_inplace |
|---|---|---|---|---|---|---|
| 1024 | 981 | 297 | 286 | 282 | 292 | 288 |
| 2048 | 2930 | 586 | 658 | 570 | 579 | 565 |
| 4096 | 6025 | 1156 | 1448 | 1132 | 1158 | 1138 |
| 5120 | 7537 | 1454 | 1815 | 1417 | 1447 | 1409 |
| 8192 | 11996 | 2339 | 2886 | 2293 | 2349 | 2295 |

`ours` writes a new output (what autograd needs); `vllm` and `ours_inplace` overwrite their input, which moves
less data. Source: [`kernel-bf16/`](evidence/l4-2026-12-11/kernel-bf16) (CUDA-graph and [FP16](evidence/l4-2026-12-11/kernel-fp16) tell the same story).

- 3.4× faster than eager at 1024, 5.1–5.2× at 2048–8192. Parity with `torch.compile`.
- 12–20 % faster than Liger's RMSNorm at 2048–8192; 2 % slower at 1024.
- In place vs vLLM's kernel: ahead at 2048 and 5120, tied at 8192, **behind 2.1 % at 1024 and 0.5 % at 4096**.
  We stopped tuning there: the kernel moves the minimum bytes at 229–232 GB/s (timed), and Nsight Compute reports
  88.0–93.3 % of nominal DRAM peak ([`ncu/forward-bf16.csv`](evidence/l4-2026-12-11/ncu/forward-bf16.csv), one warm
  launch of the same binary; `summarize.py` prints the table).

## 3. End-to-end training (SmolLM2-360M, BF16 weights, batch 4 × 2048, 100 steps, two runs per arm)

| arm | tokens/s | peak VRAM MB | loss @100 |
|---|---|---|---|
| stock | 9578 | 17079 | 2.2013 |
| stock2 | 9382 | 17079 | 2.2012 |
| ours | 11649 | 15207 | 2.2010 |
| ours2 | 11397 | 15207 | 2.2006 |
| liger_norm | 11548 | 15208 | 2.2005 |
| liger_full | 13103 | 9480 | 2.2011 |

Source: [`train/`](evidence/l4-2026-12-11/train). `patch_rms_norm` gives **+21.5 % tokens/s and −1.9 GB peak memory**
vs stock. The largest loss gap to stock is 0.0019, the size of run-to-run noise (stock vs stock 0.0017, ours vs ours 0.0020). That ties Liger's norm-only patch.
**Liger's full patch is faster (13.1k tokens/s, 9.5 GB)** because it also fuses RoPE, SwiGLU and the loss; we do not
claim to beat it. One model, one GPU.

## Reproduce

```sh
python -m pytest tests          # 13 tests on L4, log in evidence/l4-2026-12-11/tests.txt (CUDA tests skip without a GPU)
python benchmarks/kernel_bench.py OUT --dtype bfloat16 && python benchmarks/summarize.py --check
python benchmarks/gradient_diagnostic.py OUT.json    # also: --model Qwen/Qwen2.5-0.5B
python benchmarks/train_e2e.py OUT.json --arm ours   # stock | ours | liger_norm | liger_full
```

**Known gaps.** The kernel and gradient files carry hash `c24f5444…`, the shipped `kernels.cu`; train and ncu files
predate hash stamping (same source). `__init__.py` has since gained input-shape and CPU in-place checks (no kernel change).
Qwen2.5 has gradient and tiny-model tests but no real-model tokens/s. Backward speed is not benchmarked alone. Compute spent: about 10 Colab units ([log](evidence/l4-2026-12-11/colab-units.txt)).
