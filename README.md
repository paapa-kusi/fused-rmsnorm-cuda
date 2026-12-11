# Fused residual add and RMSNorm in CUDA

A PyTorch operator for residual add and RMSNorm, with first-order autograd.

```sh
python -m pip install .
```

CUDA requires a compatible PyTorch build, the CUDA toolkit and Ninja. Call
`fused_rmsnorm_cuda.load_cuda_training()` before the first CUDA call or graph
capture. `fused_rmsnorm_cuda.forward(x, residual, weight, epsilon)` returns
the normalized output and residual sum.

## Measurements

[Historical T4 comparison](index.html) ·
[Benchmark method and source revision](https://github.com/paapa-kusi/fused-rmsnorm-cuda/blob/ee4f69db30e2bf97784a35f4ced455717d9b5451/evidence/tesla-t4-colab-2026-12-06/README.md)

The T4 comparison used the benchmark implementation from that revision.
Installed-wheel GPU performance and end-to-end training are pending validation.

```sh
python benchmarks/verify_archive.py
bash .github/ci/check-wheel.sh
```

[MIT license](LICENSE)
