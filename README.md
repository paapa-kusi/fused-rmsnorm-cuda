# Fused residual add + RMSNorm in CUDA

A reproducible CUDA study of when fusing residual add and RMSNorm helps on an RTX 2070, including a shape where the result reverses under CUDA Graph replay.

[![Project checks](https://github.com/paapa-kusi/fused-rmsnorm-cuda/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/paapa-kusi/fused-rmsnorm-cuda/actions/workflows/ci.yml)
[![MIT license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](.github/workflows/ci.yml)
[![GitHub Pages deployment](https://github.com/paapa-kusi/fused-rmsnorm-cuda/actions/workflows/pages.yml/badge.svg?branch=main)](https://github.com/paapa-kusi/fused-rmsnorm-cuda/actions/workflows/pages.yml)

![RMSNorm benchmark explorer showing the split and fused execution paths with a simulation label](docs/images/showcase.png)

## Why study fusion?

Fusing the residual addition and normalization can save a launch and intermediate traffic while still producing both outputs. The archived experiments compare custom split and fused kernels with matched inputs under eager launches and CUDA Graph replay.

## Features

- CPU reference and deterministic synthetic demo.
- Interactive exhibits generated from checked-in benchmark receipts.
- Opt-in FP16 forward variants and a functional PyTorch training path.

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

Open the [simulation](showcase/index.html), [archived measurements](showcase/measured.html), or [fusion crossover](showcase/fusion-crossover.html) directly from disk with their adjacent assets. The published exhibit is served separately through [GitHub Pages](https://paapa-kusi.github.io/fused-rmsnorm-cuda/).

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

Candidate forward ablations, same-device framework comparisons, p99, measured DRAM bandwidth, CUDA backward performance, and model throughput remain unmeasured.

## Roadmap

The next hardware milestone is a candidate FP16 capture with parity checks and Nsight Compute counters. Inspect the plan offline with `python3 -B production/bench_roofline.py --print-plan`, then follow the [runtime gate](HANDOFF.md#next-hardware-gate). [Candidate and optional comparison plan](docs/kernel-main-plan.md)

## License

[MIT](LICENSE) © 2026 Paapa Kusi.
