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

From a fresh clone, install into your PyTorch environment.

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

## Tesla T4 results

At FP16 **4096×8192**, the packed kernel reached **269.0 GB/s (84.1% of nominal peak)** in a separate eager Nsight Compute capture. Original fused reached 240.3 GB/s (75.1%). The packed kernel moved 27.1% fewer measured DRAM bytes.

| FP16 shape | Mode | PyTorch p50 / p95 (µs) | Packed p50 / p95 (µs) | Paired PyTorch / packed |
| --- | --- | ---: | ---: | ---: |
| 1×4096 | Eager | 81.184 / 112.352 | 20.320 / 32.736 | 4.061× |
| 1×4096 | Graph | 29.504 / 40.736 | 17.632 / 26.400 | 1.665× |
| 4096×8192 | Eager | 2,226.176 / 2,246.720 | 1,175.616 / 1,187.872 | 1.894× |
| 4096×8192 | Graph | 2,216.448 / 2,228.608 | 1,169.408 / 1,181.600 | 1.896× |

Each row uses 120 paired rounds from one T4 timing process. PyTorch runs the eager add, RMSNorm and output-copy API, either directly or through graph replay. The default `torch.compile` arm failed the FP16 rounding canary and was excluded. vLLM, Liger and native BF16 are unmeasured.

[Full matrix, ablation and reproduction](evidence/tesla-t4-colab-2026-12-06/README.md) · [Raw CUDA events](evidence/tesla-t4-colab-2026-12-06/timings.csv) · [Nsight exports](evidence/tesla-t4-colab-2026-12-06/ncu/)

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

The T4 measurements cover one GPU session and one independent timing process. DRAM counters cover one eager shape per ablation arm. FP32 backward was slower than PyTorch, and the synthetic single-layer FP16 decode experiment gained 1.3% by median paired latency ratio. Full-model throughput and a matched PyTorch RTX 2070 run remain unmeasured.

## Roadmap

The next hardware milestone is an independent repeat with clock telemetry and a matched framework baseline on the RTX 2070. Inspect the plan offline with `python3 -B production/bench_roofline.py --print-plan`, then follow the [runtime gate](HANDOFF.md#hardware-blockers). [Candidate and optional comparison plan](docs/kernel-main-plan.md)

## License

[MIT](LICENSE) © 2026 Paapa Kusi.
