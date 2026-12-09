# Fused residual add + RMSNorm in CUDA

**1.894× over PyTorch eager** for one residual add + RMSNorm call on a Tesla T4, with FP16 inputs at 4096×8192. The packed CUDA kernel uses 128-bit loads and stores. It keeps rounded residuals in registers across the reduction to avoid rereading them.

| Path | Median latency | p95 latency |
| --- | ---: | ---: |
| PyTorch eager | 2,226.176 µs | 2,246.720 µs |
| Packed CUDA | 1,175.616 µs | 1,187.872 µs |

PyTorch timed the add, RMSNorm and output copy. Both paths passed checks on the residual and normalized output. The speedup is the median of 120 within-round ratios from one timing process. A separate Nsight Compute capture measured **84.06% of nominal T4 DRAM peak** for the packed kernel.

[One-chart exhibit](https://paapa-kusi.github.io/fused-rmsnorm-cuda/) · [Raw timings](evidence/tesla-t4-colab-2026-12-06/timings.csv) · [Parity, profiler and reproduction](evidence/tesla-t4-colab-2026-12-06/README.md)

## Where it helps

- At this size, using 128-bit loads and stores and retaining residuals reduced measured DRAM traffic by 27.1% compared with the original fused CUDA kernel. [T4 ablation](evidence/tesla-t4-colab-2026-12-06/README.md#nsight-compute-ablation)
- Packed FP16 was close to vLLM on L4. The custom BF16 graph path trailed vLLM on all ten measured shapes. [Same-stack L4 comparison](evidence/nvidia-l4-vllm-colab-2026-12-07/README.md)
- Whole-model training speed remains unverified.

## Run it

Recompute the archived comparison from raw CUDA events using Python 3.10+.

```sh
python3 -B -m production.plot_roofline
```

Install the operator into an environment with PyTorch 2.13 or newer, below 3.0.

```sh
python -m pip install .
```

The package exposes `fused_rmsnorm_cuda.forward` with FP32 and FP64 first-order autograd. Call `load_cuda_training()` to build it with compatible CUDA PyTorch, nvcc and Ninja. The T4 FP16 measurement uses the separate packed benchmark kernel.

[Kernel design](DESIGN.md) · [More measurements and failed experiments](FINDINGS.md) · [Development](START.md) · [MIT license](LICENSE)
