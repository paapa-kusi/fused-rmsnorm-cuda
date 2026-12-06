# Tesla T4 FP16 residual add + RMSNorm

One Colab Linux T4 (SM75, 4 MiB L2) ran PyTorch 2.14.1+cu130 and nvcc 13.0.88 with driver 580.82.07. The three matching source fingerprints and the predeclared input seeds are in [invocation.json](invocation.json).

## Forward timings

All five eligible arms wrote the FP16-rounded residual sum to `r` and the weighted normalized result to `x`. PyTorch ran `r.add_(x)`, `F.rms_norm` with explicit epsilon, and `x.copy_` into the original output buffer. All three operations were timed. Custom kernels used FP32 accumulation after residual rounding, with epsilon 1e-5. Untimed checks covered seeded tensors and a changed-input rounding fixture in both modes. The event interval began after the input reset and a synchronized 16 MiB eviction pass.

Each mode and shape has 120 rounds of one CUDA-event-timed call per arm in shuffled order. The run produced **12,000 events** and **100 passing parity records**. The quantiles use nearest rank. Ratios use the median of the within-round baseline time divided by the packed time. One timing process gives within-run variation only. Eager event intervals can include gaps while the host submits work. The automatic clock snapshots could not uniquely identify the device.

| Shape | Mode | PyTorch p50 / p95 (µs) | Packed p50 / p95 (µs) | Paired PyTorch / packed |
| --- | --- | ---: | ---: | ---: |
| 1×4096 | Eager | 81.184 / 112.352 | 20.320 / 32.736 | 4.061× |
| 1×4096 | Graph | 29.504 / 40.736 | 17.632 / 26.400 | 1.665× |
| 4096×8192 | Eager | 2,226.176 / 2,246.720 | 1,175.616 / 1,187.872 | 1.894× |
| 4096×8192 | Graph | 2,216.448 / 2,228.608 | 1,169.408 / 1,181.600 | 1.896× |

[All ten shapes, both modes, five arms and p99](summary.csv) · [Raw rows](timings.csv) · [Parity](parity.jsonl) · [Receipt](receipt.json)

![Measured forward latency by shape and mode](latency.png)

The default `torch.compile` arm compiled and failed the exact final-output rounding canary on all ten shapes. In the separate diagnostic at 1×4096, the residual was exact and three of four distinct normalized outputs differed. Timing for this arm was withheld in both modes. vLLM and Liger were absent in the approved environment and unmeasured. T4 lacks native BF16. [Exclusions](parity-exclusions.jsonl) · [Readback](rounding-diagnostic.json)

## Nsight Compute ablation

The profiled shape, FP16 4096×8192, has 128 MiB of live activation buffers plus its weight vector. Nsight Compute 2025.3 separately measured one eager CUDA kernel execution per variant. The numerator sums DRAM read and write counters. The denominator is the active profiled kernel duration. Percentages use the T4's nominal 320 GB/s. ECC was enabled. Profiled SM clocks were about 945 MHz for original fused and packed, and 915 MHz for shuffle. The profiler did not collect graph DRAM counters or achieved occupancy.

| Eager kernel | Change | Event p50 / p95 (µs) | DRAM read / write (MB) | Measured DRAM GB/s | Nominal peak | Registers/thread |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original fused | Scalar loads and shared-memory tree | 1,657.280 / 1,674.848 | 263.98 / 156.04 | 240.31 | 75.10% | 28 |
| Shuffle | Warp reduction and one shared-memory exchange | 1,562.016 / 1,572.928 | 256.64 / 155.18 | 253.70 | 79.28% | 28 |
| Packed vector | 128-bit loads/stores and rounded values retained across reduction | 1,175.616 / 1,187.872 | 155.05 / 150.98 | 269.00 | 84.06% | 48 |

The packed kernel moved **27.14% fewer measured DRAM bytes** than original fused. These captures measure the combined effect of vector loads/stores and retaining the rounded residual. The compiler reported zero spills for both packed widths. All three variants used one 256-thread block per row. The unprofiled graph rate for the packed variant is **229.56 GB/s by logical payload divided by p50**. This rate uses the operator's interface bytes and a CUDA event interval.

[Raw Nsight export and derived arithmetic](ncu/) · [Compiler register/spill report](candidate-ptxas.txt) · [NVIDIA Turing memory specifications](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf#page=66)

![Measured DRAM bandwidth against T4 nominal peak](dram-roofline.png)

The integrated profiler initially rejected graph profiling combined with application replay. Separate eager application-replay captures on the same VM succeeded. They enabled collection only around the prepared kernel with `--cache-control none --clock-control none --profile-from-start off`. The design uses a pre-run eviction pass. Cache residency was not inferred from the event times.

## Backward and single-layer decode

Both studies used the same T4, one timing process, and 120 matched pairs of eight calls per event interval. Each p95 describes averages of eight calls. PyTorch eager and the custom path used identical seeds and deterministic synthetic tensors.

| Workload | PyTorch p50 / p95 (µs) | Custom p50 / p95 (µs) | Paired PyTorch / custom |
| --- | ---: | ---: | ---: |
| FP32 backward, 128×4096 | 205.096 / 239.704 | 215.644 / 245.828 | 0.944× |
| FP16 single-layer token step, 4096 hidden, 128 attention context | 1,798.912 / 1,840.300 | 1,775.652 / 1,812.220 | 1.013× |

Backward measured both input gradients and the weight gradient on retained autograd graphs. The largest weight-gradient delta was 7.63e-6. The decode step included attention, a fixed synthetic KV cache, two RMSNorm sites and a gated MLP. It yielded **563.17 vs 555.89 layer tokens/s** from p50. This experiment used one random-weight layer and established no model or service throughput.

[Backward timings](backward-timings.csv) · [Backward parity](backward-parity.json) · [Decoder timings](decoder-timings.csv) · [Decoder parity](decoder-parity.json) · [Executed notebook cell](secondary-cell.py)

## Reproduce

The measurement runner is pinned at `14f562ea9036c92f9b89773f0118a1dd9d8b48df`. On the T4 Linux runtime, use an x86-64 compiler, Ninja, CUDA PyTorch and compatible SM75 nvcc.

```sh
python -B production/bench_roofline.py --device t4 --check-runtime
python -B production/bench_roofline.py --device t4 --run --optional-arm torch_compile --output ./t4-run
```

For each eager profiler target, set `METHOD` to `custom_fused`, `candidate_shuffle` or `candidate_vector` and use a new export path.

```sh
ncu --replay-mode application --cache-control none --clock-control none --profile-from-start off \
  --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second \
  --export "./t4-run/$METHOD" python -B production/bench_roofline.py --device t4 \
  --_profile-target 9 "$METHOD" eager --output ./t4-run
ncu --import "./t4-run/$METHOD.ncu-rep" --csv --page raw --print-units base --print-kernel-base demangled
```

The recorded secondary notebook cell used the runner and extension sources in `/content` and read the primary build in `/content/rmsnorm-t4-result`. The CSVs preserve all timing rows and counter values. The public JSON and text exports redact GPU UUIDs. The original JSONL, logs and binary Nsight reports were retained privately. The SHA-256 of the original forward timing JSONL is `e8c57c3567d716c23b8845ce51246e617d82e8890ad2d2a7d092775ac895ad32`.
