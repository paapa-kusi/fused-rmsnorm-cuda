# Direct vLLM comparison on NVIDIA L4

The vLLM comparison used the same L4 allocation as the [stock L4 study](../nvidia-l4-colab-2026-12-07/README.md) and a separate Python environment with PyTorch 2.11.0+cu130 and vLLM 0.20.1. It called `vllm._custom_ops.fused_add_rms_norm` directly. This is an operator comparison. Liger, Inductor, backward and Nsight profiling are reported in the stock run where available.

The guard checked one NVIDIA L4 at SM89. Both output buffers passed seeded and changed-input parity for all arms on all ten shapes in eager and CUDA Graph modes. There are 14,400 FP16 event rows, 7,200 BF16 event rows and 180 shape-mode-arm parity records. Each cell uses 120 paired, shuffled, one-call rounds. A 192 MiB eviction pass is outside each CUDA event interval. BF16 uses 16-bit storage and FP32 accumulation on native-BF16-capable hardware.

| Storage at 4096×8192 | Mode | Custom p50 / p95 (µs) | vLLM p50 / p95 (µs) | PyTorch p50 / p95 (µs) | PyTorch / custom | vLLM / custom |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FP16, packed | Eager | 1,167.360 / 1,183.744 | 1,182.720 / 1,200.128 | 2,036.736 / 2,050.048 | 1.747× | 1.014× |
| FP16, packed | Graph | 1,163.264 / 1,186.816 | 1,166.336 / 1,181.696 | 2,033.664 / 2,048.000 | 1.748× | 1.002× |
| BF16, shuffle | Eager | 1,208.320 / 1,220.608 | 1,178.624 / 1,190.912 | 2,034.688 / 2,050.016 | 1.684× | 0.975× |
| BF16, shuffle | Graph | 1,207.296 / 1,218.464 | 1,166.336 / 1,181.696 | 2,031.616 / 2,046.976 | 1.682× | 0.965× |

Ratios are medians of baseline divided by candidate latency within each round. Quantiles are nearest rank. Packed FP16 led on all ten eager shape medians and four graph shape medians. At the headline graph shape, the custom median paired advantage was about 0.2%, while its p95 was higher than vLLM’s. The two captures used identical input digests. Per-sample clocks were unavailable. At 16×8192 graph replay, its paired ratio versus vLLM was 0.897×. BF16 shuffle led on two eager shape medians. vLLM led on all BF16 graph shape medians, with a paired ratio of 0.375× for the custom path at 1×8192.

[Full derived matrix](summary.csv) · [Raw FP16](fp16/timings.csv) · [Raw BF16](bf16-storage/timings.csv) · [Install and runtime status](commands.jsonl) · [Runtime versions](torch-selected.stdout.txt) · [vLLM admission](vllm-admission.stdout.txt)

The forward source was pinned at `b33a78f02777308d3da3570ac56cdcb0dba553e1`. Reproduce using the `l4-vllm` profile in the [Colab notebook](../../bench/colab_t4_baselines.ipynb).
