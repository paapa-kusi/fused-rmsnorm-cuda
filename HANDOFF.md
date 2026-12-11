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
- Gradient JSONs have no kernel hash and ran on the reverted barrier variant (same numerics). Rerun
  `benchmarks/gradient_diagnostic.py` on the installed wheel to stamp them (a few minutes on an L4).
- Qwen2.5 has no real-model tokens/s; backward is not benchmarked alone; `patch_rms_norm` covers Llama and Qwen2 only.
- Blind cross-family review (gemini-4-argon) is pending quota; the checklist is in the PR description. No sign-off yet.
- Merge to `main` and the Pages deploy need Paapa's approval. Colab: all runtimes stopped, about 10 units spent (788.13 left).
