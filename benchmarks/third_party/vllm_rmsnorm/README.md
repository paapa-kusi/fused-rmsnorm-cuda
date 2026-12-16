# Vendored vLLM v0.20.1 fused add + RMSNorm (comparison baseline only)

Not part of the installed package. `benchmarks/kernel_bench.py` builds it through `check.build` against the same
PyTorch it benchmarks and calls it as the in-place baseline. The kernel mutates `input` and `residual` in place
and leaves `weight` intact. `binding.cpp` is ours: it was widened from 4096/8192 FP16 to any width, FP16 or BF16.
It requires contiguous, disjoint tensors on one CUDA device. The files under `upstream/` are unmodified.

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
