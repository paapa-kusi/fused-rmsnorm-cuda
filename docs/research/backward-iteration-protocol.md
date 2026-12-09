# Deterministic backward experiment plan

Base `0db00ec81e6002cf3e147d157710a9ae5e9f820d`. Candidate code and hardware results are pending. The previous L4 capture at FP32 128×4096 reports 146.688 µs custom versus 133.000 µs PyTorch p50 and a 0.908× paired ratio. It cannot distinguish kernel time, launch gaps or cache traffic. [Previous receipt](../../evidence/nvidia-l4-colab-2026-12-07/README.md#backward)

## Decision record

1. **Backward kernel.** Retain the existing three-kernel path as the control. The candidate writes fixed-order weight-gradient partials as part of input-gradient calculation and finishes them in a second fixed-order kernel. Keep explicit selection until physical parity, bitwise repetition, and speed gates pass. The ablation compares original and candidate on identical inputs and the same autograd and measurement path.
2. **Benchmark.** Include both output gradients. Check dX, dR, and dγ against the same pure-PyTorch reference. Report exact repeatability separately from numerical agreement across implementations. Use paired within-round baseline/candidate ratios, p50, p95, sample counts, and a separate profiler capture. Include the 128×4096 historical shape and one shape whose live set exceeds L4 L2. A candidate win requires a paired ratio above 1 against PyTorch. Treat 80% of nominal DRAM peak at the large shape as the research target, separately from latency. Keep both old-wheel and Liger controls with applicable mutation and casting settings. Record an unavailable Liger path explicitly.
3. **Vendored comparison.** If backward completes within the same approved L4 runtime, validate the pinned vLLM v0.20.1 CUDA source on SM89 against the same Torch and packed FP16 workload. Keep its results separate from the archived installed-wheel vLLM rows. Any compile or parity failure withholds its timing.
4. **Hardware order.** Preflight the approved Windows RTX 2070 via the existing SSH route and `t3gpu` environment. Use only the approved workspace. If compiling or profiling is unavailable there, use one L4 allocation capped at 30 GPU-minutes, with balances checked before and after. Stop the session after capture. No installations outside the isolated runtime and no additional sessions.

## Reporting

Keep raw events, checks, source identifiers, and Nsight counters in a new named device folder under `evidence/` only after physical execution. Use hardware counter traffic and active kernel time for reported DRAM bandwidth. Track profiler effects and the performance of the full backward independently. Research and implementation PRs require Claude or Gemini review and CI, with merges held for explicit approval.
