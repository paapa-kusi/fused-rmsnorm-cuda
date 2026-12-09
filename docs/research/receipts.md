# CUDA research receipts

Baseline `0db00ec81e6002cf3e147d157710a9ae5e9f820d`, the merged standalone vLLM build release. Each lane uses a separate local `research/*` worktree. The [pinned research-depth skill](https://github.com/vtrivedy/skills/blob/0bfbf8cbc5f4f3d91c00c9a6d037879c20c8265b/skills/research-depth/SKILL.md) requires one question, a concrete boundary in prior work, and a test that can falsify the proposed advance.

Thread links are internal provenance references. The checks and artifacts in this directory are available to public readers.

## Research launches

- `deterministic-backward` uses `claudeAgent/claude-sonnet-5-5`. Thread ID `mcp:launch:524d96af5b79978f8b781dccf83c670e230a8b5eba6837ec3a979ace225dd233`, run ID `run:thread:mcp%3Alaunch%3A524d96af5b79978f8b781dccf83c670e230a8b5eba6837ec3a979ace225dd233:ordinal:1`. [CUDA PhD | Backward at the roofline](t3-thread://v2/f063e254-81ca-447d-a5bc-967c0f5354b8/mcp:launch:524d96af5b79978f8b781dccf83c670e230a8b5eba6837ec3a979ace225dd233)
- `int8-epilogue` uses `antigravity/gemini-4-hydrogen`. Thread ID `mcp:launch:914d0fed1656dff198c723db03c62a2c0ecdcf5638a84c5c2632d9d023dd80da`, run ID `run:thread:mcp%3Alaunch%3A914d0fed1656dff198c723db03c62a2c0ecdcf5638a84c5c2632d9d023dd80da:ordinal:1`. [CUDA PhD | RMSNorm plus tokenwise INT8](t3-thread://v2/f063e254-81ca-447d-a5bc-967c0f5354b8/mcp:launch:914d0fed1656dff198c723db03c62a2c0ecdcf5638a84c5c2632d9d023dd80da)
- `fusion-crossover` uses `codex/gpt-6.2-sol`. Thread ID `mcp:launch:45030953ce356dbbd1c348c7073cf6cf6663d02172ed090ccc940fff4640fb3a`, run ID `run:thread:mcp%3Alaunch%3A45030953ce356dbbd1c348c7073cf6cf6663d02172ed090ccc940fff4640fb3a:ordinal:1`. [CUDA PhD | Predict the eager and graph fusion crossover](t3-thread://v2/f063e254-81ca-447d-a5bc-967c0f5354b8/mcp:launch:45030953ce356dbbd1c348c7073cf6cf6663d02172ed090ccc940fff4640fb3a)

The existing comparator draft remains open. This round uses archived evidence, locally reproducible source checks, and labeled analytical bounds. A new Colab allocation remains outside the current approval.

## Peer defenses

Each reviewer used a different provider from the lane author and independently checked the decisive claim.

- Fusion crossover author result `3e059dca637907b9afab91fdb53efc6fb40de1bc`. Claude Sonnet 5.5 independently parsed the raw RTX archive and verified the T4 and L4 transfer counterexamples. Initial verdict was changes requested on scope and wording, with all checked arithmetic reproduced. The synthesis clarifies retrospective feature selection, measurement differences, the omitted T4 eager loss and the absence of a shape where the policy choice differs. It also explicitly recomputed the count across both modes as 100 process/shape/mode cells. [Falsify the CUDA fusion-crossover finding](t3-thread://v2/f063e254-81ca-447d-a5bc-967c0f5354b8/thread:delegated-task:command%3Amcp%3A56bc469d-8c52-497d-9fdc-64f4812bb8d1%3Adelegate-task%3A3abecec6-6f21-49dc-b914-f22996cc8c96)

- INT8 epilogue author result `f72f0be489f080ce35843bea37de707a04031a51`. The launcher recorded Gemini 4 Hydrogen as the selected model. It did not emit an executed-model field. The independent Codex `gpt-6.2-sol` defense returned changes requested. The pinned CUDA op and numerical counterexamples reproduced. The reviewer rejected inference of DRAM misses from footprint, recalculated source accesses with weights per pass, and found an additional accumulation-order witness. The synthesis removes the physical projections, reports both logical accounting models and requires parity against the exact observable CUDA output contract. [Falsify the SM75 INT8 epilogue result](t3-thread://v2/f063e254-81ca-447d-a5bc-967c0f5354b8/thread:delegated-task:command%3Amcp%3A56bc469d-8c52-497d-9fdc-64f4812bb8d1%3Adelegate-task%3A6eee51d8-b7a6-45db-a373-52cee4b9c379)

- Deterministic backward author result `568b01bab90bb794fb22ab4319bc6a21b7c55384`. Antigravity Gemini 4 Hydrogen independently reproduced the raw L4 quantiles, 0.908× paired ratio, 119 of 120 slower rounds, CUDA source structure, and prior art. It requested changes to the claimed hot-cache performance bound, the QuACK program count, and source details. The synthesis qualifies the traffic model and inferred launches, adds the 116-program sensitivity, and corrects the Liger allocation and PyTorch gamma tile. [Falsify the deterministic backward roofline finding](t3-thread://v2/f063e254-81ca-447d-a5bc-967c0f5354b8/thread:delegated-task:command%3Amcp%3A56bc469d-8c52-497d-9fdc-64f4812bb8d1%3Adelegate-task%3A28eeae61-f267-49d9-b419-dc29d2167bc5)

The coordinator reran the crossover replay, the backward receipt recomputation including both tile counts, and the INT8 arithmetic witnesses after addressing the peer findings. All work remains local and no additional hardware was allocated.

Claude Sonnet 5.5 independently reran the decisive checks on `41b265f` and approved the research diff. The final wording edits reconcile the INT8 activation-byte summary and distinguish GEMM output width from the element count.
