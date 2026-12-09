# FP32 deterministic backward on NVIDIA L4

One Colab L4 (SM89) ran on December 9, 2026 UTC. The runtime passed six CUDA kernel tests and reported PyTorch 2.14.1+cu130. The displayed balance went from 798.85 to 798.73 compute units. The runtime was stopped after export and Colab reported no active sessions.

## Retained eager autograd

Each method has 120 paired CUDA event batches of eight calls per shape. Paired speedups divide the baseline time by the fused time for each round and take the median. The fused path passed PyTorch parity for dX, dR, and dγ. The output digests agreed across two processes with ten evaluations each.

| Shape | Fused p50 / p95 (µs) | PyTorch p50 / p95 (µs) | Original p50 / p95 (µs) | Liger p50 / p95 (µs) | Paired vs PyTorch | Paired vs original | Paired vs Liger |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128×4096 | 147.840 / 165.760 | 146.176 / 162.688 | 153.728 / 172.544 | 399.744 / 422.656 | 0.986× | 1.046× | 2.720× |
| 16384×4096 | 5667.712 / 5682.176 | 9154.176 / 9175.424 | 8177.664 / 8205.824 | 7806.976 / 7824.768 | 1.615× | 1.443× | 1.377× |

PyTorch beat the candidate in 71 of 120 small-shape rounds. The large-shape candidate won all 120 rounds against every baseline.

## Direct backward profiling

Nsight Compute measured DRAM read and write bytes and active kernel duration with kernel replay and cache control. The sums below divide DRAM bytes by active kernel time. The nominal L4 peak is 300 GB/s. These profiles time the direct CUDA operator.

| Shape | Path | Kernels | DRAM bytes | Active kernel time (µs) | GB/s | Nominal peak |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 128×4096 | Original | 3 | 11,876,736 | 49.280 | 241.01 | 80.34% |
| 128×4096 | Fused | 2 | 8,253,184 | 34.208 | 241.26 | 80.42% |
| 16384×4096 | Original | 3 | 2,157,553,792 | 7977.280 | 270.46 | 90.15% |
| 16384×4096 | Fused | 2 | 1,491,090,304 | 5542.304 | 269.04 | 89.68% |

At 16384×4096 the profiled fused path transferred 30.9% fewer DRAM bytes at similar throughput. Nsight Compute 2025.3.1.0 recorded zero DRAM write bytes at 128×4096. The small-shape bandwidth rows therefore use reads alone. The large-shape rows include both read and write counters. Telemetry exports redact the device UUID.

## Vendored vLLM forward comparison

The separate FP16 capture used vendored vLLM v0.20.1 CUDA source at `132765e3560659ff63ebd236203672e991b70e08`. The recorded binary contained SM89 code. All ten shapes passed eager and graph parity with 120 rounds per method, shape, and mode. At 4096×8192 the project vector kernel and vLLM had median latencies of 1165.312 and 1189.888 µs eager, and 1163.264 and 1166.336 µs under graph replay. The paired vLLM/vector ratios were 1.019× eager and 1.001× graph. The graph result is near parity. The backward numbers above are for FP32 training.

## Reproduction

The source manifest identifies the staged candidate and pinned L4 forward runner. Use a single L4 with the captured runtime, Ninja, Liger, and the CUDA toolkit. From that source run `python -B -m bench.backward_compare --device l4 --build-dir build --output backward`, then repeat with `--parity-only` in a fresh process and directory. The benchmark's `--print-plan` supplies the Nsight commands. For the forward comparison, run `python -B bench/l4_vllm_standalone.py --run --runner-root pinned-l4-runner --output vllm-vendored-sm89` using the exact pinned runner sources.
