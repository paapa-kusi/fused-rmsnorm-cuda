# Tesla T4 external-baseline repeat

One Linux Tesla T4, CUDA 13.0, and PyTorch 2.14.1+cu130 ran the same ten-shape event protocol as the earlier T4 capture. Liger-Kernel 0.8.6 with Triton 3.8.0 used in-place add, RMSNorm with FP32 `gemma` casting and zero weight offset, and output copy. The install attempt did not produce a usable vLLM import. Pip's joint install failed in an old Numba dependency, and its separate vLLM attempt hit the 120-second timeout. [Install diagnostics](pip-all.stderr.txt) · [vLLM import diagnostic](vllm-admission.stderr.txt)

Each shape and mode has 120 randomized paired rounds. The FP16 run has 14,400 resolved observations and 120 parity groups. BF16 storage has 7,200 observations and 60 parity groups. Rounding, both output buffers and graph changed-input checks passed for all admitted arms. Timings exclude resetting inputs and the 16 MiB eviction pass. The dataset is from one session, so the quantiles describe variation within the run.

| Storage and shape | Mode | Custom p50 / p95 (µs) | PyTorch p50 / p95 (µs) | Liger p50 / p95 (µs) | Paired × vs PyTorch | Paired × vs Liger |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FP16 4096×8192 | Eager | 1,173.504 / 1,185.920 | 2,217.376 / 2,231.456 | 1,975.296 / 1,988.704 | 1.890 | 1.684 |
| FP16 4096×8192 | Graph | 1,170.336 / 1,178.080 | 2,211.840 / 2,222.048 | 1,968.128 / 1,981.664 | 1.890 | 1.682 |
| BF16 storage 4096×8192 | Eager | 1,935.392 / 2,244.576 | 2,217.088 / 2,236.640 | 1,977.312 / 1,995.584 | 1.148 | 1.023 |
| BF16 storage 4096×8192 | Graph | 1,930.432 / 1,947.648 | 2,212.320 / 2,223.328 | 1,970.176 / 1,980.288 | 1.146 | 1.020 |
| BF16 storage 1×8192 | Graph | 49.152 / 54.656 | 36.160 / 40.448 | 19.360 / 26.656 | 0.720 | 0.398 |

FP16 uses the packed vector candidate. BF16 uses the scalar shuffle candidate with BF16 storage and FP32 compute on SM75, which has no native BF16 ALU. Each ratio is the median of baseline latency divided by candidate latency in the same round. [All shape and arm summaries](summary.csv) · [FP16 raw CUDA events](fp16/timings.csv) · [BF16 raw CUDA events](bf16-storage/timings.csv)

## FP16 Nsight ablation

Each row is one separately profiled eager kernel at 4096×8192. The denominator is the active duration of that kernel, and nominal peak is 320 GB/s. The packed candidate moved 27.17% fewer counter bytes than the original fused kernel.

| Kernel | Read + write bytes | Active duration (ns) | Measured DRAM GB/s | Nominal peak |
| --- | ---: | ---: | ---: | ---: |
| Original fused | 420,119,328 | 1,744,576 | 240.81 | 75.25% |
| Warp shuffle | 411,292,928 | 1,622,368 | 253.51 | 79.22% |
| Packed vector | 305,975,040 | 1,147,776 | 266.58 | 83.31% |

[Original counters](ncu-export-custom_fused.csv) · [Shuffle counters](ncu-export-candidate_shuffle.csv) · [Packed counters](ncu-export-candidate_vector.csv)

## Reproduce

The capture runner is pinned at `a2858f1779055a8c3bbafe56d8fb127213d729c4`. The [Colab notebook](https://colab.research.google.com/github/paapa-kusi/fused-rmsnorm-cuda/blob/caf0a1923f2c52fde88e8926a96bd63deb891105/bench/colab_t4_baselines.ipynb) records installation and runtime diagnostics and downloads the raw receipt. `SHA256SUMS` covers the public artifact files. The capture manifest lists the full ZIP, including the original timing JSONL retained alongside the run.
