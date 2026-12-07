# Project handoff

The installable operator exposes functional residual add plus RMSNorm through `fused_rmsnorm_cuda.forward`. It returns the normalized activations and the residual sum and registers first-order gradients for both inputs and the weight. CPU supports contiguous FP32/FP64 matrices. CUDA uses the bundled training kernel, compiled once per process by an explicit `load_cuda_training()` call. The packed FP16 inference implementation and its benchmark remain separate. [API and installation](README.md#install-and-use) · [Design](DESIGN.md)

## What works

- Build and install the Python wheel from a fresh checkout with `python -m pip install .`. The [wheel smoke](.github/ci/check-wheel.sh) installs the artifact outside the checkout and exercises CPU forward, odd-width FP64 gradcheck and the unavailable-CUDA diagnostic.
- The functional training operator now supplies metadata for PyTorch fake-tensor dispatch. CPU FP64 forward and both-output gradients match eager execution when traced through AOTAutograd. CUDA compiler integration and Inductor performance remain open. [Training checks](tests/test_training.py)
- Reproduce the README numbers and check immutable receipts with `bash .github/ci/check-evidence.sh`. The [T4 capture](evidence/tesla-t4-colab-2026-12-06/README.md) includes a matched FP16 inference win, a slower FP32 training backward, and a smaller result for a synthetic decoder layer. The packed inference result is outside the training wheel's claims.

## Open work

1. Extend installed-wheel GPU validation beyond the L4 FP32 forward and gradient checks. Graph replay, repeatability and additional training shapes remain open. [L4 evidence](evidence/nvidia-l4-colab-2026-12-07/README.md)
2. Validate BF16 and the FP16 packed kernel through the public wheel interface before expanding its training dtype contract. The external-comparator captures use separate, pinned benchmark sources.
3. Profile the backward reduction against same-input PyTorch. The installed wheel passed local correctness checks inside a pinned pretrained SmolLM2 decoder. Measure matched CUDA model throughput before making a model speed claim. [Model receipt](evidence/smollm2-135m-cpu-correctness-2026-12-07/README.md)

The evidence CI job enforces Radon CC ≤10 in active Python source, including the operator, benchmark, exhibit generators and Pages staging. Historical captures remain immutable. [Competitive assessment](docs/competitive.md)

## Hardware blockers

The T4 and L4 Colab captures used approved subscription compute units. The notebook also supports a browser-started runtime. A fresh allocation depends on account eligibility. The Alienware RTX 2070 had CUDA PyTorch in `t3gpu` and no discoverable nvcc. Use a free authorized runtime or an approved workspace-local CUDA toolchain for the next GPU acceptance run.

The standalone FP16 vLLM comparator compiled and loaded on Linux with PyTorch 2.11.0+cu130 and nvcc 13.0.88. The binary contains SM75 code. Its T4 eager and graph parity and latency still need an approved runtime. [Source and hardware commands](bench/third_party/vllm_rmsnorm/README.md) · [Build receipt](evidence/vllm-sm75-linux-build-2026-12-07/build-receipt.json)
