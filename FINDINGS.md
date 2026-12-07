# Findings

1. **Packed FP16 reached 84.1% of nominal T4 bandwidth.** At 4096×8192, the original fused kernel reached 240.31 GB/s and the packed kernel reached 269.00 GB/s, an 8.96 percentage-point gain against the 320 GB/s specification. Packed loads and register retention reduced the measured DRAM bytes by 27.14% in separate eager Nsight captures. [Ablation and raw counters](evidence/tesla-t4-colab-2026-12-06/README.md#nsight-compute-ablation)
2. **The external speedup depends on launch mode.** At FP16 1×4096, the packed kernel's paired ratio versus PyTorch add, RMSNorm and copy was 4.061× eager and 1.665× under CUDA Graph replay. At 4096×8192 the paired ratio was 1.894× eager and 1.896× graph. Each comparison used 120 rounds. [Matched T4 matrix](evidence/tesla-t4-colab-2026-12-06/summary.csv)
3. **Compilation changed the FP16 output at rounding boundaries.** Default `torch.compile` passed the initial smoke test, then failed the rounding canary for every benchmark shape. At 1×4096 the residual was exact and three of the four distinct normalized outputs differed. All compiled timing rows were excluded. [Raw diagnostic](evidence/tesla-t4-colab-2026-12-06/rounding-diagnostic.json)
4. **Operator gains had a small effect on the measured layer.** The synthetic FP16 attention/MLP token step reached 563.17 versus 555.89 layer tokens/s, a 1.013× paired ratio. FP32 backward at 128×4096 lost with a 0.944× paired PyTorch/custom ratio. Both used 120 matched pairs and passed output or gradient checks. [Secondary measurements](evidence/tesla-t4-colab-2026-12-06/README.md#backward-and-single-layer-decode)
5. **A row cutoff failed on the RTX 2070 holdout.** On the archived FP32 graph workload at 24×3072, the row cutoff selected split and increased latency 10.2% versus always fused, with zero wins in 36 matched pairs. The separate FP32 warp rewrite also missed its 1.05× adoption gate. [Dispatch holdout](showcase/dispatch-holdout.html) · [Warp intervention](showcase/warp-intervention.html)

## Legacy fused event-time audit

Each row is one shape and mode on one Windows RTX 2070 across three sequential captures. Ranges use the conventional median as p50 and nearest-rank p95, so p95 is the largest batch average in each small capture. Batch averages do not describe per-request tail latency. The derived percentage uses the 448 GB/s nominal specification as its denominator. The legacy captures did not record the DRAM counters needed for a roofline point.

| Shape and mode | Samples per capture | p50 µs | p95 µs | Estimated activation payload GB/s | Estimated share of nominal |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 eager 256 × 4097 | 10 | 66.0896–66.5365 | 66.5680–67.3590 | 252.21–253.92 (`16N`) | 56.30–56.68% |
| FP16 graph 128 × 4096 | 12 | 19.6020–20.2650 | 20.6460–21.6700 | 206.97–213.97 (`8N`) | 46.20–47.76% |

[FP32 raw captures and manifest](evidence/rtx2070-2026-12-03/) · [FP16 raw captures and summary](evidence/rtx2070-win-fp16-2026-12-03/) · [NVIDIA nominal bandwidth specification](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf#page=70)

The FP32 crossover, dispatch holdout and warp intervention together contain 1,152 paired batches across nine processes. Each protocol keeps its own comparison and acceptance criteria. All archived GPU timings compare custom implementations on the recorded device. The L4 attempt produced no timings. The later T4 capture used a distinct same-device protocol and includes the external framework and DRAM measurements above. The offline verifier checks receipt integrity and cannot establish hardware origin on its own. [Receipt decision record](docs/sm75-replay-decision.md) · [L4 preflight](production/README.md)


## External comparator and BF16 status

The installed Colab CLI has no free-tier selector. The previous T4 allocation used compute units from the account balance. The fallback Kaggle browser showed **Login** and **Sign Up**, so no free runtime was allocated for this attempt. The vLLM and Liger installs, CUDA parity and timings are pending. There is no observed installation error for either package.

The staged BF16 path uses BF16 storage, FP32 compute, and explicit round-to-nearest-even conversions on SM75. The exact rounding fixtures and odd-width CUDA tests are staged. Native BF16 execution on Ampere and later hardware is outside this study.
