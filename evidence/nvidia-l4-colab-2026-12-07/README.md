# NVIDIA L4 FP16 and BF16 comparison

The stock-stack capture used one NVIDIA L4, PyTorch 2.14.1+cu130, CUDA 13.0 and an SM89 build. Forward timings use the ten-shape matrix and 120 shuffled, paired, one-call CUDA event samples per shape and mode. The 192 MiB eviction pass is outside the event interval, and the L4 has 48 MiB of L2. Only the large profiled working set is used for headline bandwidth. [Invocation and input fingerprints](fp16/invocation.json) · [BF16 invocation](bf16-storage/invocation.json)

PyTorch eager and Liger-Kernel 0.8.6 (Triton 3.8.0, FP32 `gemma` casting, zero offset) passed exact residual and changed-input parity in both modes. Liger composed add, RMSNorm and copy. Default `torch.compile` could execute its smoke tests, then failed the exact changed-input rounding canary on ten FP16 shapes and four BF16 shapes. The six remaining BF16 shapes failed seeded numerical parity. Neither mode has compiled timing rows. vLLM was absent in the stock PyTorch environment. [FP16 exclusions](fp16/parity-exclusions.jsonl) · [BF16 exclusions](bf16-storage/parity-exclusions.jsonl)

| Storage at 4096×8192 | Mode | Custom p50 / p95 (µs) | PyTorch p50 / p95 (µs) | Liger p50 / p95 (µs) | Paired × vs PyTorch | Paired × vs Liger |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FP16, packed | Eager | 1,095.680 / 1,112.064 | 2,058.240 / 2,072.576 | 1,953.792 / 1,967.104 | 1.878 | 1.783 |
| FP16, packed | Graph | 1,090.560 / 1,106.944 | 2,058.240 / 2,071.552 | 1,954.816 / 1,967.104 | 1.885 | 1.792 |
| BF16, scalar shuffle | Eager | 1,134.592 / 1,144.832 | 2,058.240 / 2,074.624 | 1,951.744 / 1,967.104 | 1.814 | 1.721 |
| BF16, scalar shuffle | Graph | 1,131.520 / 1,142.784 | 2,060.288 / 2,074.592 | 1,952.768 / 1,965.024 | 1.820 | 1.726 |

Ratios are medians of baseline divided by candidate latency in the same round. Quantiles are nearest rank. The dataset has 14,400 FP16 and 7,200 BF16 resolved event observations. The L4 supports native BF16, and this scalar BF16-storage kernel widens arithmetic to FP32 before narrowing the stored outputs. The matrix covers widths 4096 and 8192. [Full summaries](summary.csv) · [Raw FP16](fp16/timings.csv) · [Raw BF16](bf16-storage/timings.csv)

## Eager Nsight ablation

One launch per arm at 4096×8192. The working set exceeds L4 L2, and bandwidth is measured read plus write bytes divided by active kernel duration. The nominal peak is 300 GB/s. [NVIDIA Ada whitepaper, L4 specifications](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf#page=40)

| Kernel | Read + write bytes | Active duration (ns) | DRAM GB/s | Nominal peak |
| --- | ---: | ---: | ---: | ---: |
| FP16 original fused | 312,781,312 | 1,145,632 | 273.02 | 91.01% |
| FP16 warp shuffle | 310,625,152 | 1,152,640 | 269.49 | 89.83% |
| FP16 packed vector | 304,051,456 | 1,126,176 | 269.99 | 90.00% |
| BF16 warp shuffle | 311,843,456 | 1,163,360 | 268.05 | 89.35% |

On L4, the FP16 packed candidate had **1.045×** lower paired latency than original fused in the separate eager timing run. It moved **2.79%** fewer measured DRAM bytes, compared with **27.17%** on the T4 repeat. Original fused reached a slightly higher bandwidth because it moved more bytes. The two devices differ in L2 size and architecture; the data alone do not isolate which property accounts for the different traffic.

[Nsight original](ncu-export-fp16-custom_fused.csv) · [FP16 shuffle](ncu-export-fp16-candidate_shuffle.csv) · [FP16 packed](ncu-export-fp16-candidate_vector.csv) · [BF16 shuffle](ncu-export-bf16-storage-candidate_shuffle.csv)

## Backward

The installed wheel built its CUDA extension on this L4. At FP32 128×4096, the custom backward p50/p95 was **146.688 / 156.416 µs**, versus **133.000 / 139.904 µs** for PyTorch autograd. The paired ratio was **0.908×** over 120 rounds. This used an eager retained autograd tape with eight backward calls per event sample and no L2 eviction. The maximum weight-gradient difference was **7.63e-6**. [Raw backward](backward/timings.csv) · [Gradient parity](backward/parity.json)

The forward runner was pinned at `b33a78f02777308d3da3570ac56cdcb0dba553e1`, and the installed package was pinned at `a20fabb43d15739e0260add32eb55ae4665a5134`. The [notebook](../../bench/colab_t4_baselines.ipynb) includes the L4 setup and timing recipe.
