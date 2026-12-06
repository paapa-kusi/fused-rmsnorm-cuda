# Benchmark protocol

The harness uses FP32 inputs, residual sums and outputs. The shared CPU reference computes the mean square in double precision from the rounded residual sum. Both CUDA paths must produce finite normalized outputs within `2e-5 + 2e-5 × |reference|` and numerically equal residual sums on the same inputs. Inputs come from MT19937 seeded with 2027 and include exact cancellation. The suite covers rows 1, 16 and 256 and widths 1, 255, 1024 and 4097.

Each shape receives 20 warmup calls per path, followed by a device synchronization. Each of 10 rounds takes one sample per path and alternates the first path. A sample is the elapsed time between synchronized CUDA events on the default stream divided by 100 calls. It can include GPU idle time between enqueued launches. Allocations, host-to-device transfers, parity checks and warmup are outside event intervals. The reported median is across batch averages.

Logical traffic is estimated at 24 bytes per element for fused (read x, residual, z and gamma, write z and y) and 28 for unfused (one additional read of z for the reduction). This count treats gamma as a logical read per element. Actual DRAM traffic would require hardware counters.

## Reproduce on an RTX 2070

In a Windows Developer Command Prompt with the CUDA toolkit, Visual Studio C++ tools and Python already installed, run from the repo root. Stop at any nonzero exit and retain its diagnostics.

```bat
where nvcc
nvcc --version
nvidia-smi --query-gpu=index,name,driver_version --format=csv
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
build\Release\rmsnorm.exe --bench > timings-1.csv 2> metadata-1.txt
py -3 app.py validate timings-1.csv --metadata metadata-1.txt > report-1.txt
build\Release\rmsnorm.exe --bench > timings-2.csv 2> metadata-2.txt
py -3 app.py validate timings-2.csv --metadata metadata-2.txt > report-2.txt
```

With a single-config generator use `build\rmsnorm.exe`. Verify the sidecars name the RTX 2070 and show `sm=75` before comparing the two runs' per-shape medians. Save the OS driver version from `nvidia-smi` alongside the run files. The sidecars record CUDA driver API compatibility, runtime version and compile-time toolkit version.

Validation requires all 240 unique samples, their expected shape, repeat and path order, finite positive timings, and a complete matching-protocol sidecar. Keep each CSV with its own stderr sidecar. The validator checks structure and protocol fields. File provenance still depends on retaining the original run artifacts.

The archived Colab notebook embeds an earlier harness snapshot. The current protocol uses the native source in `src/`.

## Recorded RTX 2070 evidence

The [December 3 capture](evidence/rtx2070-2026-12-03/capture.json) used direct nvcc 12.8.93 with `-std=c++17 -O3 -arch=sm_75` and MSVC 2022 x64 on Windows 11. A separate parity invocation passed, followed by three sequential complete timing invocations. The [recorded build command](evidence/rtx2070-2026-12-03/build-run.cmd) and raw evidence are included. Use [the measured exhibit](showcase/measured.html) to inspect all three runs by shape. Its headline divides each unfused median by the corresponding fused median; the CLI paired median ratio below is a different statistic.

## Same-device, repeated comparison

Capture two separate benchmark invocations using an identical binary, device, driver, build flags and protocol. Preserve the build/CTest log, complete CSV and stderr sidecars, source revision (and dirty-diff fingerprint if relevant), capture date, OS driver version, device selection, and whether the GPU had competing work, throttling or changing power settings. Do not pool different devices or infer a general CUDA speedup from one card. Retain both results, including losses and ties.

```sh
python3 -B app.py compare timings-1.csv timings-2.csv \
  --metadata-a metadata-1.txt --metadata-b metadata-2.txt > paired-comparison.json
```

This comparison checks protocol and reported hardware fields across captures, verifies every expected timing sample, and rejects files with identical timings even if their rows were reordered. It records SHA-256 hashes of each input, which locate exact artifacts but cannot prove their origin or independence. For each shape and capture, it matches batches by repeat and reports median delta (unfused minus fused), median paired ratio (unfused divided by fused), faster-batch counts and ties. Minimum, median, nearest-rank p90 and maximum describe the ten batch averages, not the distribution of individual launches. Sign agreement across two captures is a repeatability check, not statistical significance. The original 12 shapes include edge cases and three width-4097 stress points; they are not a deployment workload.

## Optional Colab CLI preparation

For a separately authorized Colab run, start with one **L4** capture if the selected runtime offers it. Generate the source-only task file locally:

```sh
python3 -B showcase/prepare_colab.py /tmp/rmsnorm-colab-l4.py --gpu L4
```

This command only writes the file. The generated runner accepts its explicitly selected GPU (T4 7.5, L4 8.9, A100 8.0, or H100 9.0), checks actual hardware and nvcc support for that architecture, verifies source fingerprints, and requires standalone parity before timing. It does not install tools or switch devices. Verify hosted availability and funding separately before executing. For repeatability, retain another capture with the same named GPU, toolchain and reported driver. Never pool different cards or label cloud timings as RTX 2070 measurements.
