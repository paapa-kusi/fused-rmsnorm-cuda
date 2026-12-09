# Fused residual add + RMSNorm in CUDA

A pip-installable PyTorch residual add and RMSNorm operator with first-order autograd and a separate CUDA performance study.

[![Project checks](https://github.com/paapa-kusi/fused-rmsnorm-cuda/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/paapa-kusi/fused-rmsnorm-cuda/actions/workflows/ci.yml)
[![MIT license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](.github/workflows/ci.yml)
[![GitHub Pages deployment](https://github.com/paapa-kusi/fused-rmsnorm-cuda/actions/workflows/pages.yml/badge.svg?branch=main)](https://github.com/paapa-kusi/fused-rmsnorm-cuda/actions/workflows/pages.yml)

![RMSNorm benchmark explorer showing the split and fused execution paths with a simulation label](docs/images/showcase.png)

## Why study fusion?

Transformer inference repeats residual addition and normalization across layers and tokens. Fusing them can remove a launch and cut memory traffic while preserving both outputs. Measuring the operator and a decoder layer shows how much of that gain carries into inference work.

## Features

- CPU reference and deterministic synthetic demo.
- Interactive exhibits generated from checked-in benchmark receipts.
- Opt-in FP16 forward variants and a functional PyTorch training path.

## Install and use

From a fresh clone, install into an environment with PyTorch 2.13 or newer (below 3.0). Archived captures retain their original environments.

```sh
python -m pip install .
```

```python
import torch
from fused_rmsnorm_cuda import forward

x = torch.randn(2, 7, requires_grad=True)
residual = torch.randn_like(x)
weight = torch.ones(7, requires_grad=True)
normalized, residual_sum = forward(x, residual, weight)
normalized.sum().backward()
```

All tensors must share a device and dtype. Pass contiguous FP32 or FP64 matrices and a matching channel vector. For CUDA, select a CUDA-enabled PyTorch build and matching nvcc first, put Ninja on PATH, and call `fused_rmsnorm_cuda.load_cuda_training()` once before moving this example to CUDA or starting graph capture. The wheel bundles CUDA source for this explicit build. The public training path supports first-order eager autograd. Mixed-precision training and compiler integration await validation.

[Competitive assessment](docs/competitive.md) · [Install and gradient check](.github/ci/check-wheel.sh)

## Quickstart

From the repository root with Python 3.10+, run:

```sh
python3 -B app.py demo
python3 -B -m unittest discover -s tests -q
bash .github/ci/check-evidence.sh
```

The demo uses a deterministic synthetic fixture. The first four output lines are:

```text
source=simulated
rows,width,path,samples,median_us_per_call,estimated_logical_bytes_per_call
1,1,unfused,10,1.45,28
1,1,fused,10,1.45,24
```

## Usage

Open the [benchmark explorer](showcase/explorer.html) for the Tesla T4 comparison and its receipts. The [simulation](showcase/index.html), [archived measurements](showcase/measured.html), and [fusion crossover](showcase/fusion-crossover.html) exhibits also run directly from disk with their adjacent assets. The published exhibit is served separately through [GitHub Pages](https://paapa-kusi.github.io/fused-rmsnorm-cuda/).

## Headline comparison with vLLM

This separate L4 capture paired vLLM 0.20.1 with PyTorch 2.11.0+cu130. The stock L4 results below use PyTorch 2.14.1+cu130. All ten shapes passed seeded and changed-input parity in eager and CUDA Graph modes, with 120 paired rounds per cell. [Raw events and full matrix](evidence/nvidia-l4-vllm-colab-2026-12-07/README.md)

| Storage at 4096×8192 | Mode | × vs vLLM fused_add_rms_norm | Custom p50 / p95 (µs) | vLLM p50 / p95 (µs) | × vs PyTorch |
| --- | --- | ---: | ---: | ---: | ---: |
| FP16, packed | Eager | 1.014× | 1,167.360 / 1,183.744 | 1,182.720 / 1,200.128 | 1.747× |
| FP16, packed | Graph | 1.002× | 1,163.264 / 1,186.816 | 1,166.336 / 1,181.696 | 1.748× |
| BF16, scalar shuffle | Eager | 0.975× | 1,208.320 / 1,220.608 | 1,178.624 / 1,190.912 | 1.684× |
| BF16, scalar shuffle | Graph | 0.965× | 1,207.296 / 1,218.464 | 1,166.336 / 1,181.696 | 1.682× |

Packed FP16 was close to vLLM at the headline shape, with a higher custom graph p95, and vLLM led in BF16 graph replay at all ten shapes. At BF16 1×8192, the custom graph path's paired ratio was 0.375×. [Same-stack L4 timings](evidence/nvidia-l4-vllm-colab-2026-12-07/summary.csv)


The T4 vLLM timing is unavailable. The combined install failed during Numba dependency preparation, and the separate vLLM install timed out. [T4 install results](evidence/tesla-t4-colab-2026-12-07/README.md)

## Tesla T4 results

At FP16 **4096×8192**, the packed kernel reached **269.0 GB/s (84.1% of nominal peak)** in a separate eager Nsight Compute capture. Original fused reached 240.3 GB/s (75.1%). The packed kernel moved 27.1% fewer measured DRAM bytes.

| FP16 shape | Mode | PyTorch p50 / p95 (µs) | Packed p50 / p95 (µs) | Paired PyTorch / packed |
| --- | --- | ---: | ---: | ---: |
| 1×4096 | Eager | 81.184 / 112.352 | 20.320 / 32.736 | 4.061× |
| 1×4096 | Graph | 29.504 / 40.736 | 17.632 / 26.400 | 1.665× |
| 4096×8192 | Eager | 2,226.176 / 2,246.720 | 1,175.616 / 1,187.872 | 1.894× |
| 4096×8192 | Graph | 2,216.448 / 2,228.608 | 1,169.408 / 1,181.600 | 1.896× |

Each row uses 120 paired rounds from one T4 timing process. PyTorch runs the eager add, RMSNorm and output-copy API, either directly or through graph replay. The default `torch.compile` arm failed the FP16 rounding canary and was excluded. That capture had no vLLM, Liger or BF16 timings.

[Full matrix, ablation and reproduction](evidence/tesla-t4-colab-2026-12-06/README.md) · [Raw CUDA events](evidence/tesla-t4-colab-2026-12-06/timings.csv) · [Nsight exports](evidence/tesla-t4-colab-2026-12-06/ncu/)

## T4 and L4 external baselines

Each row below reports 120 paired rounds at 4096×8192. Ratios divide baseline latency by the custom candidate latency in each round, then take the median. Eager and CUDA Graph results are separate.

| GPU, storage | Mode | Custom p50 / p95 (µs) | × vs PyTorch | × vs Liger | × vs vLLM |
| --- | --- | ---: | ---: | ---: | ---: |
| Tesla T4, packed FP16 | Eager | 1,173.504 / 1,185.920 | 1.890× | 1.684× | Unmeasured |
| Tesla T4, packed FP16 | Graph | 1,170.336 / 1,178.080 | 1.890× | 1.682× | Unmeasured |
| Tesla T4, BF16 storage | Eager | 1,935.392 / 2,244.576 | 1.148× | 1.023× | Unmeasured |
| Tesla T4, BF16 storage | Graph | 1,930.432 / 1,947.648 | 1.146× | 1.020× | Unmeasured |
| NVIDIA L4, packed FP16 | Eager | 1,095.680 / 1,112.064 | 1.878× | 1.783× | Unmeasured in this stack |
| NVIDIA L4, packed FP16 | Graph | 1,090.560 / 1,106.944 | 1.885× | 1.792× | Unmeasured in this stack |
| NVIDIA L4, BF16 | Eager | 1,134.592 / 1,144.832 | 1.814× | 1.721× | Unmeasured in this stack |
| NVIDIA L4, BF16 | Graph | 1,131.520 / 1,142.784 | 1.820× | 1.726× | Unmeasured in this stack |

The T4 repeat measured **266.58 GB/s (83.31% of peak)** for packed FP16 at 4096×8192. Liger used separate add, RMSNorm and copy. The failed vLLM install produced no timing rows. T4 BF16 storage uses FP32 compute on SM75, which lacks native BF16 arithmetic. [Raw T4 repeat, complete matrix and ablations](evidence/tesla-t4-colab-2026-12-07/README.md)

L4 native-capable BF16 reached **268.05 GB/s (89.35% of peak)** with FP32 RMS accumulation. Packed FP16 reached **269.99 GB/s (90.00%)**. Default `torch.compile` failed parity on all ten L4 shapes in each dtype. Every FP16 shape and four BF16 shapes failed the changed-input rounding canary. The other six BF16 shapes failed seeded numerical parity. None have timing rows. The installed FP32 backward kernel ran on L4 and lost to PyTorch at 128×4096. [L4 matrix, parity, counters and backward](evidence/nvidia-l4-colab-2026-12-07/README.md)

![Measured T4 and L4 DRAM bandwidth for the separate eager 4096×8192 profiler captures](evidence/colab-t4-l4-2026-12-07-dram.png)

Select the matching T4 or L4 runtime and the `t4`, `l4`, or `l4-vllm` experiment profile, then choose **Runtime → Run all**. The notebook exports one ZIP with timings, parity, profiler output, and failed-arm diagnostics. [Open the reproducibility notebook in Colab](https://colab.research.google.com/github/paapa-kusi/fused-rmsnorm-cuda/blob/main/bench/colab_t4_baselines.ipynb)

## Archived measurements

These CUDA event results came from one Windows RTX 2070 used as a display GPU. Each range spans three captures.

| Case | Samples per capture | Measured result |
| --- | --- | --- |
| FP32, 1 × 4096, custom split vs fused | 12 paired 80-call batches per mode | Median paired split/fused latency ratio **1.889–1.943× eager** and **0.865–0.867× graph** |
| FP32 eager, 256 × 4097, legacy custom fused | 10 batches | p50 66.0896–66.5365 µs/call · p95 66.5680–67.3590 µs/call |
| FP16 graph, 128 × 4096, legacy custom fused | 12 batches | p50 19.6020–20.2650 µs/call · p95 20.6460–21.6700 µs/call |

The quantiles describe batch averages. The frozen row threshold missed its holdout gate and the warp-shuffle rewrite missed its adoption gate. [Raw evidence and findings](FINDINGS.md) · [Dispatch holdout](showcase/dispatch-holdout.html) · [Warp intervention](showcase/warp-intervention.html)

## How it works

The split path writes the residual sum before launching the normalization kernel. The fused path computes the same two outputs in one launch. Both calculate RMS statistics across each row. The graph harness replays captured launches with fixed buffers and compares paired CUDA event intervals. [Kernel design and timing protocol](DESIGN.md)

### Repository map

| Path | Role |
| --- | --- |
| [`src/`](src/) | Native CUDA benchmark and C++ CPU reference |
| [`production/`](production/) | CUDA extensions, FP16 candidate benchmark, and PyTorch training path |
| [`evidence/`](evidence/) | Raw captures, checksums, and derived summaries |
| [`showcase/`](showcase/) | Static exhibits and deterministic generators |
| [`tests/`](tests/) | CPU checks, fixture tests, and opt-in CUDA training tests |

## Development

The [CI guide](.github/ci/README.md) lists development checks and dependencies. [Start here](START.md) for the project workflow. Use the [design notes](DESIGN.md), [native FP32 protocol](BENCHMARK.md), and [native Windows FP16 protocol](windows/README.md) to interpret and reproduce their respective experiments.

## Limitations

Each T4 or L4 capture uses one paired timing process per dtype. DRAM counters cover one eager shape per ablation arm. FP32 backward was slower than PyTorch, and the synthetic single-layer FP16 decode experiment gained 1.3% by median paired latency ratio. Full-model throughput and a matched PyTorch RTX 2070 run remain unmeasured.

## Roadmap

The next hardware milestone is an independent repeat with clock telemetry and a matched framework baseline on the RTX 2070. Inspect the plan offline with `python3 -B production/bench_roofline.py --print-plan`, then follow the [runtime gate](HANDOFF.md#hardware-blockers). [Candidate and optional comparison plan](docs/kernel-main-plan.md)

## License

[MIT](LICENSE) © 2026 Paapa Kusi.
