# CUDA research receipts

Baseline `0db00ec81e6002cf3e147d157710a9ae5e9f820d`, the merged standalone vLLM build release. Each lane uses a separate local `research/*` worktree. The [pinned research-depth skill](https://github.com/vtrivedy/skills/blob/0bfbf8cbc5f4f3d91c00c9a6d037879c20c8265b/skills/research-depth/SKILL.md) requires one question, a concrete boundary in prior work, and a test that can falsify the proposed advance.

## Research launches

- `deterministic-backward` uses `claudeAgent/claude-sonnet-5-5`. Thread ID `mcp:launch:524d96af5b79978f8b781dccf83c670e230a8b5eba6837ec3a979ace225dd233`, run ID `run:thread:mcp%3Alaunch%3A524d96af5b79978f8b781dccf83c670e230a8b5eba6837ec3a979ace225dd233:ordinal:1`. [CUDA PhD | Backward at the roofline](t3-thread://v2/f063e254-81ca-447d-a5bc-967c0f5354b8/mcp:launch:524d96af5b79978f8b781dccf83c670e230a8b5eba6837ec3a979ace225dd233)
- `int8-epilogue` uses `antigravity/gemini-4-hydrogen`. Thread ID `mcp:launch:914d0fed1656dff198c723db03c62a2c0ecdcf5638a84c5c2632d9d023dd80da`, run ID `run:thread:mcp%3Alaunch%3A914d0fed1656dff198c723db03c62a2c0ecdcf5638a84c5c2632d9d023dd80da:ordinal:1`. [CUDA PhD | RMSNorm plus tokenwise INT8](t3-thread://v2/f063e254-81ca-447d-a5bc-967c0f5354b8/mcp:launch:914d0fed1656dff198c723db03c62a2c0ecdcf5638a84c5c2632d9d023dd80da)
- `fusion-crossover` uses `codex/gpt-6.2-sol`. Thread ID `mcp:launch:45030953ce356dbbd1c348c7073cf6cf6663d02172ed090ccc940fff4640fb3a`, run ID `run:thread:mcp%3Alaunch%3A45030953ce356dbbd1c348c7073cf6cf6663d02172ed090ccc940fff4640fb3a:ordinal:1`. [CUDA PhD | Predict the eager and graph fusion crossover](t3-thread://v2/f063e254-81ca-447d-a5bc-967c0f5354b8/mcp:launch:45030953ce356dbbd1c348c7073cf6cf6663d02172ed090ccc940fff4640fb3a)

The existing comparator draft remains open. This round uses archived evidence, locally reproducible source checks, and labeled analytical bounds. A new Colab allocation remains outside the current approval.

## Peer defenses

Pending author results. Each defense must use a different provider, independently execute the decisive check where possible, and record objections and a verdict.

- Fusion crossover author result `3e059dca637907b9afab91fdb53efc6fb40de1bc`. Claude Sonnet 5.5 independently parsed the raw RTX archive and verified the T4 and L4 transfer counterexamples. Initial verdict was changes requested on scope and wording, with all checked arithmetic reproduced. The synthesis clarifies retrospective feature selection, measurement differences, the omitted T4 eager loss and the absence of a shape where the policy choice differs. It also explicitly recomputed the count across both modes as 100 process/shape/mode cells. [Falsify the CUDA fusion-crossover finding](t3-thread://v2/f063e254-81ca-447d-a5bc-967c0f5354b8/thread:delegated-task:command%3Amcp%3A56bc469d-8c52-497d-9fdc-64f4812bb8d1%3Adelegate-task%3A3abecec6-6f21-49dc-b914-f22996cc8c96)
