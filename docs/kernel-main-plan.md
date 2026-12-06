# CUDA kernel main candidate

Base is 5aff267. The working copy and every evidence directory are frozen inputs. All work is local to this candidate and the skill ledger. Treat the mission received in the current T3 thread as the spec. Nothing runs on a physical GPU until the final gate. One hardware invocation only. No public action, paid compute, new accounts, Windows permission changes, or private transfers. Measurements from simulated fixtures stay labeled.

## Task 1 — Forward ablations

Implement one opt-in CUDA extension source `production/kernel_candidate.cu`, leaving `production/kernel.cu` byte-identical as the frozen baseline. Export `run(x, r, weight, eps, variant)` with `shuffle` and `vector` ablations. Exact mutation and rounding contract of the production FP16 operation. Use explicit same-stream launch, independent contiguous tensor checks and bounds. `shuffle` isolates one warp-reduction/shared final hop from the original repeated barriers, while retaining scalar loads and second residual read. `vector` uses aligned packs of 8 FP16, keeps rounded values in registers for widths 4096/8192, stores residual and weighted output and uses the same shuffle reduction. Other widths and misaligned storage must use safe scalar shuffle, with a way to report which implementation was selected. No default production promotion. Separate FP16 hardware code from native BF16 eligibility. Add an explicit physical CUDA correctness test with fixed seeded adversarial cases, numerical oracle, deterministic repeat and skipped status if unavailable. Strong per-variant parity includes overflow and dtype-consistent NaN/Inf propagation, no claim of compilation without nvcc. Only edit the new candidate and focused tests. Review checks exactly-once loads on the intended vector path, full warp masks and barriers, integer overflow and alignment, current stream and unchanged archive.

## Task 2 — Baselines, roofline, and one-run integration

Pin device/toolkit/environment, 10 requested FP16 shapes and eager/graph as separate strata. Torch add/in-place copy semantics, dtype and order match before comparison. Compile/vLLM/Liger are separate arms with explicit eligibility gates and no silent substitutions. Gate SM75 native BF16 out and label it unsupported. Capture p50/p95/p99 for 100+ batches per shape, raw timings by process, warmup and stream sync. L2 eviction outside timed region, independently cold per measured call or graph replay boundary with no false cold claim for later nodes. Keep roofline to Nsight counter-verified DRAM working sets, 448 GB/s physical specification and measured achieved clock/throughput separate, preserve ptxas/NCU raw reports and replay mode. Capture commands and error output. Do not run online during implementation.

## Task 3 — Backward and PyTorch integration

Derive dX, dR and dGamma, including upstream gradient from the residual output. Define an out-of-place differentiable API for training with two-stage dGamma, graph and inference mutation contracts explicitly separate. Test the smooth FP32 formula with autograd gradcheck and dtype-specific parity for rounded inputs. Add torch.library schema/autograd registration as appropriate. Stage a one-layer same-input decode comparison. Run hardware only in final task.

## Task 4 — Consolidation and defensive review

Count product, tests, docs and frozen evidence separately. Prove behavior and golden reproduction before removing any code. Archive historical releases by their immutable commits, never delete unique live/rebuild capabilities or audit trails. Red team uses local benign malformed and adversarial input validation only, blue team adds failing regressions and fixes, review findings and repeat two clean rounds where feasible. Preserve original worktrees.

## Task 5 — Exhibit and CI

Audit actual supported pages and states at three requested resolutions, capture matched screenshots and run accessibility/score tools if available, record gaps if absent. Add local CI configuration for the checks that can run and a gated Pages workflow, validate locally, no remote action or synthetic badges. README pitches measured contribution, presents honest results and tested quickstart. DESIGN and FINDINGS explain byte math, occupancy, counter evidence, backward and failed odds with exact provenance.

## Task 6 — Broad review and single invocation

Whole-branch fresh review, run CPU/golden gates and compare LOC. Preflight only through already authorized routes. Execute a single coordinated approved physical run only with correct dependencies and hardware access. On failure keep stderr and do not retry. Report N/A for unchecked comparators, backward, p99 and roofline; report exact blockers and only measured résumé claims. Leave candidate main clean, with no merge, publication or remote.
