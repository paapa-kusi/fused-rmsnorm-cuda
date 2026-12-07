# CUDA benchmark

Use `python3 -B production/bench_roofline.py --print-plan` to inspect the active protocol.
The [published T4 evidence](../evidence/tesla-t4-colab-2026-12-06/README.md) provides the original pinned hardware command, raw samples, parity checks and Nsight counters.
Run `bash .github/ci/check-evidence.sh` to verify archived fingerprints and reproduce the published results and showcase outputs on a CPU.

The separate L4 preflight and the earlier SM75 runner were retired from the active benchmark tree.
Their exact CLI contracts, verification tests and documentation remain available in the [pinned historical revision](https://github.com/paapa-kusi/fused-rmsnorm-cuda/tree/a7bd2f8b5aa3db81052435819afcc9e67ab33bd3/production).
The L4 preflight produced no performance measurements.
