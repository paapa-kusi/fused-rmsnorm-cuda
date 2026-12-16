# Handoff (claude/v5-cuda, 2026-12-11)

State: wheel unified (BF16/FP16/FP32 forward + deterministic backward, `torch.library` ops, `patch_rms_norm`),
L4 evidence recorded in `evidence/l4-2026-12-11/`, README tables recomputed by `benchmarks/summarize.py --check`.
Tuning is closed by decision; the single-barrier forward experiment was reverted (shipped `kernels.cu` sha256
`c24f5444acb69f56c39b672d42bc793db8b075545a635f74037fcc6fe88f789d`).

Tests: 13 passed on the L4 against the installed wheel (`evidence/l4-2026-12-11/tests.txt`); on a CPU-only machine the
CUDA tests skip. `.github/ci/check-wheel.sh` is the install smoke check.

Not merged on purpose: the earlier Codex branch `handoff/gpt-rmsnorm-wheel` (HANDOFF.md only, atop `simplify/proof-first`)
and its wheel code. This branch rebuilt the wheel, so merging would duplicate it.

Remaining concerns
- Gradient JSONs were rerun on 2026-12-13 and carry kernel hash `c24f5444…`: fused kernel 0 failing in isolation; the
  whole-model 4-sigma outlier counts are non-zero for both stock and fused.
- Qwen2.5 has no real-model tokens/s; backward is not benchmarked alone; `patch_rms_norm` covers Llama and Qwen2 only.
- Known limits (from the review, not fixed): the scalar-path backward (FP64, odd widths) fails loudly above ~2.1M rows because
  `gamma_partials_scalar` puts row tiles in `gridDim.y`; `patch_rms_norm` targets current transformers (keyword-only layer
  args, tensor or tuple returns), not versions before 4.45; mixed dtypes cast the weight to the activation dtype.
- Blind review (Antigravity "Orchestrator (Argon)"): attempt 1 hit its quota with no verdict. Attempt 2, on 4e182da, returned REJECT
  for one blocker: `test_bf16_gradient_is_closer_to_fp64_than_pytorch_bf16` took its FP64 truth at unrounded inputs with an
  unseeded RNG and failed CI on about 9 % of draws. Fixed (truth at the BF16 sum, fixed seeds; 0 of 300 seeds fail). Also fixed from its
  notes: residual-shape check, README loss-gap wording. Its other findings are listed above or disclosed. A fresh review of the
  fixed head is still required before sign-off; nothing here is signed off.
- Attempt 3 (re-review of fc85787): SIGN-OFF, no blockers, scope limited to CPU-checkable behaviour (the reviewer has no GPU, so CUDA
  execution, graph capture and compile on CUDA rest on the builder's L4 logs). It also found the README quick-start unpacking three
  values from `add_rms_norm` (returns two) and a 0-D `rms_norm` IndexError; both fixed after the sign-off in a README line and a
  3-line guard. Reviewer and builder are different model families; the reviewer saw the builder's PR text.
- Paapa approved the merge to `main` and the Pages deploy on 2026-12-15. Colab: all runtimes stopped, about 12 units spent (787.78 left).
- Kernel tuning is closed, including the 2.1 % gap to vLLM at width 1024.
