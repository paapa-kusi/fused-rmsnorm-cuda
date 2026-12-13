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
- Blind cross-family review: NOT done. The 2026-12-13 run (Antigravity "Orchestrator (Argon)") hit its quota after
  about 8 minutes with no verdict; no sign-off. Its partial probes led to a CPU-only in-place overlap check in
  `__init__.py` (so `package_sha256` in the kernel runtime.json predates it; `kernels.cu` is unchanged) and removal of a
  dead link in the vendored vLLM README. Retry after the quota reset (about 23:40 UTC 2026-12-13).
- Merge to `main` and the Pages deploy need Paapa's approval. Colab: all runtimes stopped, about 10 units spent (788.13 left).
