# FP32 deterministic backward on RTX 2070

Measured on one NVIDIA GeForce RTX 2070 (SM75) on Windows, with PyTorch 2.11.0+cu128, Liger Kernel 0.8.6, and Triton Windows 3.2.0.post21. The source manifest records the exact benchmark and kernel. Timing measures retained eager autograd using seeded, shuffled rounds and eight calls per CUDA event batch. Each arm has 120 batches per shape.

| Shape | Fused p50 / p95 (µs) | PyTorch p50 / p95 (µs) | Original custom p50 (µs) | Liger p50 / p95 (µs) | Paired vs PyTorch | Paired vs original | Paired vs Liger |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128×4096 | 174.648 / 246.556 | 196.132 / 253.824 | 184.836 | 405.236 / 531.968 | 1.092× | 1.060× | 2.316× |
| 16384×4096 | 4324.644 / 4340.992 | 8310.748 / 8324.092 | 7374.020 | 5966.952 / 5984.740 | 1.922× | 1.705× | 1.380× |

Speedups are medians of the within-round baseline/fused ratios. The fused arm beat PyTorch in 88/120 rounds at 128×4096 and 120/120 at 16384×4096. Six CUDA tests passed. The first attempt completed all test bodies and failed during teardown while Windows held the extension DLL open. The reported capture followed the corrected rerun.

Both shapes passed the FP32 PyTorch gradient gate for dX, dR, and dγ. Two separate processes each repeated the fused backward ten times and reported identical gradient digests for each shape. The receipts use LF line endings. The test log replaces the local Python environment path with `<t3gpu>`. All three comparator arms passed. Hardware DRAM counters were unavailable on this host.

From the source revision in the manifest, activate the CUDA 12.8 and MSVC x64 toolchain with the pinned packages above. Run:

```powershell
python -B -m bench.backward_compare --device rtx2070 --build-dir build --output backward
python -B -m bench.backward_compare --device rtx2070 --build-dir build --output backward-process-repeat --parity-only
```

Validate the inputs and gradient digests in both receipts and recompute paired statistics from the timing CSVs.
