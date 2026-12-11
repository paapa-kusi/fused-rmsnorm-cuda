# vLLM v0.20.1 direct CUDA operator for Tesla T4

The extension builds against the same imported CUDA Torch used by the benchmark.
It exposes
`torch.ops.rmsnorm_vllm_0201_sm75.fused_add_rms_norm(input, residual, weight, epsilon)`.
It mutates input and residual in place and leaves weight intact. The binding
accepts contiguous, disjoint FP16 tensors on the same CUDA device with benchmark
FP16 or BF16 and any width (the benchmark binding was widened from 4096/8192 FP16). It uses the upstream current-stream launcher and its
existing vector dispatch. Build and load once per process.

## Upstream provenance

Copyright contributors to the vLLM project. The v0.20.1 tag resolves to
`132765e3560659ff63ebd236203672e991b70e08`. The Apache-2.0 text and all seven
upstream source files are byte-identical at that commit. The six headers close
the source-local include chain, including the non-fused RMSNorm function in the
same translation unit. The remaining dependencies come from Torch and the CUDA
toolkit. Each path in [UPSTREAM.sha256](UPSTREAM.sha256) corresponds to the same
path in the pinned upstream tree. [Tag](https://github.com/vllm-project/vllm/tree/v0.20.1) ·
[Pinned source tree](https://github.com/vllm-project/vllm/tree/132765e3560659ff63ebd236203672e991b70e08/csrc) ·
[Pinned license](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/LICENSE)

The direct CUDA kernel rounds the residual sum to FP16 before accumulating the
squares and casts the weighted result once. `RMSNorm.forward_static` sums and
normalizes in FP32, stores the residual in FP16 and casts the normalized value
before multiplying by weight. The smoke check records both gates for both
outputs and checks that weight is untouched. The synthetic canary distinguishes
the contracts even when both results fit the seeded tolerance. Eligibility for
the direct rounded comparison requires its own gate in both modes. A failed
Python-native gate rules out a claim of Python-native equivalence. [Pinned CUDA source](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/csrc/layernorm_kernels.cu) ·
[Pinned Python reference](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/vllm/model_executor/layers/layernorm.py#L188-L231)

## Linux SM75 acceptance

Use one already provisioned Tesla T4 with a C++ compiler, Ninja, CUDA Torch with
SM75 support and Torch's `torch/headeronly/util/Float8_e4m3fn{,uz}.h` headers.
Use a matching CUDA toolkit with `sm_75` support and packed FP16 support (CUDA
12.0 or later). The stock T4 capture used PyTorch 2.14.1+cu130 and NVCC 13.0.88.
The extension asks for an SM75 cubin explicitly. It re-enables Torch's default
disabled half operators and conversions as upstream vLLM CMake does for CUDA
12+. Record `VLLM_BATCH_INVARIANT` with the build because it affects dispatch.
[Upstream compiler configuration](https://github.com/vllm-project/vllm/blob/132765e3560659ff63ebd236203672e991b70e08/cmake/utils.cmake#L95-L110)

Run from the checkout using the benchmark's Python:

```sh
python3 -B -m bench.third_party.vllm_rmsnorm.check source
python3 -B -m bench.third_party.vllm_rmsnorm.check fixture
python3 -B -m bench.third_party.vllm_rmsnorm.check smoke --output /tmp/rmsnorm-vllm-sm75-smoke > /tmp/rmsnorm-vllm-sm75-smoke.log 2>&1
```

Use a fresh output path. Smoke builds the extension and records the compiler,
Torch, binary and source identity in `module.json`. It records seeded and
changed-input eager and graph parity at 1×4096 and 256×8192 in `parity.json`.
Use `build` in place of `smoke` for a build-only preflight on a host with CUDA-enabled Torch and the matching compiler. Both commands use the benchmark toolchain gate. Smoke also requires the T4. The smoke has no
timing path.

## Ten-shape FP16 run

After standalone smoke passes, run the benchmark on the same T4 and Torch stack:

```sh
python3 -B production/bench_roofline.py --device t4 --run --output /tmp/rmsnorm-t4-vendored-run --optional-arm vllm_vendored_sm75 > /tmp/rmsnorm-t4-vendored-run.log 2>&1
```

The receipt distinguishes the vendored build from the installed vLLM wheel.
The separate shim checks tensor arguments before invoking the upstream CUDA
launcher. Its eager latency includes those checks and Torch dispatch. The
benchmark keeps its original ten-shape order, per-round cache eviction and
eager/graph parity gates. The vendored smoke records the Python-native
comparison separately. An arithmetic mismatch there does not change the
direct CUDA gate. CUDA compilation and execution require the T4 preflight.

Archive the console log, `vllm-vendored-build/module.json`,
`vllm-vendored-parity.json`, invocation, runtime, eligibility and raw event files.
The build outputs are replaceable, so retain source and binary digests with
the measurement rather than committing the compiled extension.

## Linux build-only result

The source bundle from `5ca24d50f4649015d885978efc953cd70f55a4a7`
compiled and loaded on Linux amd64 with CUDA Torch 2.11.0+cu130 and nvcc
13.0.88. The container exposed no GPU. The benchmark's build helper resolved
the registered operator, and `cuobjdump --list-elf` identified
`rmsnorm_vllm_0201_sm75.1.sm_75.cubin` in the resulting library.
[Build identity](../../../evidence/vllm-sm75-linux-build-2026-12-07/build-receipt.json)

The build used the pinned `nvidia/cuda:13.0.2-devel-ubuntu24.04` amd64 image,
Ubuntu packages `python3`, `python3-venv`, `python3-dev`, and `ninja-build`,
and the [official cu130 Torch index](https://download.pytorch.org/whl/cu130/torch/).
After creating a fresh environment and installing `torch==2.11.0+cu130`, run
`python -B -m bench.third_party.vllm_rmsnorm.check build --output /tmp/vllm-sm75-build`
and `cuobjdump --list-elf /tmp/vllm-sm75-build/rmsnorm_vllm_0201_sm75.so`.
Run on the target T4 to establish parity and latency. The stock Colab T4
Torch 2.14.1 stack was outside this build check.
