# RMSNorm engineering upgrade brief

The next result to earn is a same-device FP16 comparison on the RTX 2070 with both outputs verified, event latency for eager and CUDA Graph replay, and a DRAM counter for a large custom-kernel case. The archived measurements establish that graph replay can reverse the measured split/fused ordering. The current checkout already has 128-bit FP16 loads and stores with register-held residual packs, a shuffle-only control, a scalar fallback, and a CUDA training implementation. All of these candidate paths still need physical validation. [Candidate source](../../production/kernel_candidate.cu) · [Training source](../../fused_rmsnorm_cuda/kernel_training.cu) · [Findings](../../FINDINGS.md)

## Archived latency

Windows RTX 2070 display GPU, three captures per row. Values are microseconds per call derived from CUDA event batch averages. Each capture's p50 is its median and p95 is nearest rank. With 10 or 12 observations, p95 is the maximum batch average. The ranges give the minimum and maximum capture statistics. These data supply legacy operator comparisons and no independent framework timing. [Raw files and arithmetic](../../FINDINGS.md#legacy-fused-event-time-audit)

| Legacy custom fused | Batch observations per capture | p50 range (µs) | p95 range (µs) | Estimated activation payload rate | Estimated fraction of nominal 448 GB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 eager, 256 × 4097 | 10 | 66.0896–66.5365 | 66.5680–67.3590 | 252.21–253.92 GB/s | 56.30–56.68% |
| FP16 graph, 128 × 4096 | 12 | 19.6020–20.2650 | 20.6460–21.6700 | 206.97–213.97 GB/s | 46.20–47.76% |

FP32 1 × 4096 had paired median split/fused ratios of 1.889–1.943× eager and 0.865–0.867× under replay. At 24 × 3072 the graph holdout dispatcher was 10.2% slower than always fused and won 0 of 36 pairs. A separate FP32 warp change missed its 1.05× gate at both target shapes. These data support keeping comparisons by shape and mode. A causal explanation of the reversal needs profiling of the participating kernels and cache state. [Crossover](../../showcase/fusion-crossover.html) · [Holdout](../../showcase/dispatch-holdout.html) · [Warp intervention](../../showcase/warp-intervention.html)

## Public reference points and acceptance protocol

- **Hardware and counters.** Turing is SM75 and CUDA documents native BF16 for SM80 or newer. Record native BF16 as unsupported on RTX 2070 and give any later BF16 device its own table. NVIDIA lists nominal bandwidth of 448 GB/s for the RTX 2070. Query the installed Nsight Compute metric set and capture raw DRAM bytes, active duration, the available DRAM sustained-peak metric, achieved occupancy, registers/spills, and memory sector or transaction efficiency. Report `(read bytes + write bytes) / active time` and the ratio to 448 GB/s separately from the profiler's own sustained-peak percentage. Request counter permission only through the authorized host workflow. Record profiler clock/cache options and display load since they affect repeatability. [Turing tuning guide](https://docs.nvidia.com/cuda/turing-tuning-guide/) · [CUDA floating-point support](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-programming-guide/05-appendices/mathematical-functions.html) · [Turing whitepaper](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf#page=70) · [Nsight Compute profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
- **Matched mutation and precision.** Benchmark `r.add_(x); x.copy_(F.rms_norm(r, ..., weight=w, eps=1e-5))` so eager, compiled and custom arms expose the same updated buffers. Keep Inductor compilation and graph setup outside timing. vLLM mutates both buffers and has a CUB reduction with an aligned eight-element fast path. Its exact intermediate cast sequence must be checked against the pinned implementation. Liger implements plain RMSNorm and supports casting and weight-offset modes. Compose it with residual add and output copy and qualify it only after passing parity. A same-shape plain normalization timing can be descriptive in a separate workload table. Use exact FP16 residual equality, unchanged weights, and the current independent FP64 oracle with one FP16 residual rounding and `atol=0.002, rtol=0.001` for normalized output. The changed-input graph canary must distinguish rounding order and stale replay. Record the actual version and availability of each optional arm. [PyTorch RMSNorm API](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.rms_norm.html) · [vLLM CUDA source](https://github.com/vllm-project/vllm/blob/main/csrc/layernorm_kernels.cu) · [vLLM platform requirements](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/#requirements) · [Liger source](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/rms_norm.py) · [Current oracle and canary](../../production/bench_roofline.py)
- **Public performance context.** QuACK reports roughly 3 TB/s, about 90% of H100 peak, as modeled memory throughput for its CuTe DSL kernels at larger reduction dimensions. Its report includes RMSNorm and public framework comparators. Its 128-bit copies, warp/block reductions and spill-aware choices inform this study. H100 memory and cluster operations, QuACK's modeled-byte methodology, and the distinct residual-mutation contract make the published figure context for the proposed 80–90% goal. Only the matched RTX 2070 counter capture can establish that result here. [QuACK memory-bound kernels](https://github.com/Dao-AILab/quack/blob/main/media/2025-07-10-membound-sol.md)
- **Measurement design.** Use the existing matrix of rows {1, 16, 128, 1024, 4096} and widths {4096, 8192}. Reset identical inputs and run the 16 MiB eviction write before the measured event interval. Record 120 paired single-execution rounds per arm and mode, with seeded order and repeat the process at least three times for between-process ranges. Preserve event readings and flag resolution-limited ranks. Report p50, p95 and any resolved p99 per process. Small cases describe latency. Profile DRAM-sized cases only, starting with 1024 × 8192 and 4096 × 8192. Profile separately from event timing, match kernel membership and check L2 counters. Exclude cache eviction and setup from attributed bytes/time. Report graph counter results as unresolved when replay membership cannot be verified. The existing runner profiles custom arms and times eligible framework arms. [Protocol and offline plan](../../docs/kernel-main-plan.md) · [Runner](../../production/bench_roofline.py)
- **Current evidence boundary.** Candidate forward speed and parity on hardware, same-device external speedups, per-execution p99, physical DRAM GB/s, CUDA backward latency, decoder tokens/s and a second GPU are unmeasured. Only archived custom timings are available. The CPU synthetic demonstration and receipt tests are fixtures. [Findings](../../FINDINGS.md) · [Runtime gate](../../HANDOFF.md#next-hardware-gate)

## Duplicate implementations and dormant paths

| Evidence | Proposed disposition |
| --- | --- |
| `production/compare.py`, `production/compare_sm75.py` and `production/bench_roofline.py` each perform runtime checks, extension builds, parity and timing/reporting. The newer runner adds cache eviction, candidate ablations and optional framework eligibility. | Make the roofline runner the route for new GPU claims. Preserve historical replay and digest contracts until dependent entry points and golden outputs have been tested. |
| `compare_colab_native.py` imports the SM75 protocol and its package pins exact source hashes. `colab_l4_preflight.py`, `package_colab.py` and `validate_colab.py` serve overlapping deployment and validation workflows. | Keep the legacy bundle offline-verifiable. Diagnose the next approved L4 session by hand with executable inventory, PyTorch CUDA version, device identity and captured stderr. No local evidence establishes missing Ninja as the cause. |
| `compare_sm75.py:764` (`TorchCase`), `:875` (`load_extension`) and `:905` (`run_live`) are reachable from its CLI. The decision record explicitly says physical v2 runs and native dispatch trace are pending. | Treat this route as physically unvalidated. Keep offline fixtures and the historical reader. Remove duplicate live code only after the old reproduction contract has a documented route and golden checks. |
| `build_crossover.py` and `build_warp.py` both parse paired captures and turn them into static exhibits. Files under `showcase/` also contain generated output. | Reuse tested common logic only when fixture output stays byte-identical. Preserve separate capture definitions and original archives. |
| `kernel.cu` and `kernel_candidate.cu` overlap in normalization and argument checks. `kernel_training.cu` has a distinct functional and autograd contract. | Keep the two forward arms as controls. Share host validation only if overlap, alignment, stream, dtype and shape checks stay equivalent. Keep the training contract functional. |

## Ranked implementation moves

Effort is estimated in focused engineering time and excludes host availability and external package setup.

| Rank | Evidence | Move | Success metric | Effort |
| ---: | --- | --- | --- | --- |
| 1 | Parser CC 60, receipt verifier 36 and timing loop 33 | Freeze offline plan, valid/invalid receipts, parser errors and derived tables as golden checks. Refactor by responsibility and preserve CLI/error behavior. | All audited product callables CC ≤ 10, with before/after reports from the same tools and unchanged goldens. | 2–4 days |
| 2 | Three overlapping comparison runners and a frozen Colab bundle | Consolidate active checks around the roofline route while retaining archived offline verification and documented reproduction. | Net product source LOC below the baseline using the same split. Existing verification and golden outputs pass. | 1–2 days |
| 3 | Legacy comparisons are internal and candidate hardware checks are pending | Run the approved SM75 preflight and matched FP16 benchmark, beginning with eager PyTorch and custom controls. Add Inductor, vLLM and Liger where installed and accepted by parity. | Three complete runs with p50/p95 by accepted arm, shape and mode, a resolved p99 or explicit unavailable entry, and recorded version and parity outcomes. | 1–2 days |
| 4 | FP16 estimate starts at 8 activation bytes/element and does not account for DRAM traffic | Collect Nsight Compute reports for wide cases with named kernel identity, bytes and active time, then plot counter-derived bandwidth against the nominal ceiling. | At least one attributable RTX 2070 baseline/candidate counter pair and a reproducible plot with raw report and available DRAM/occupancy metrics. | 1–2 days |
| 5 | Current vector arm couples packed accesses and register retention | Add the smallest missing controlled intermediate arm and measure one factor at a time against legacy fused and shuffle-only. Review SASS, register count, spills and sectors. | Matched attribution for shuffle, packing and residual retention on target shapes, including losing variants. Pursue ≥80% of nominal DRAM bandwidth as a target. | 2–3 days |
| 6 | Row-threshold policy failed holdout and the shuffle-only intervention missed its gate | Test warp-per-row, multi-row blocks and full-block choices. Keep 1-row latency distinct because fewer blocks cannot populate more SMs by grouping rows. | Preregister a target such as ≥5% p50 improvement at selected shapes and ≤3% p95 regression on holdout. Keep losing candidates in the results. | 2–3 days |
| 7 | Candidate fast path is alignment/width dependent and fallback changes execution | Expand targeted hardware checks for odd widths, offset inputs, extreme values, zero, NaN/Inf and deterministic replay. | Both output buffers match the declared reference semantics in every accepted dtype/shape, with bit-identical finite repeats for each tested execution mode. | 1 day |
| 8 | CUDA training already implements dX, dResidual and split dγ, pending physical verification | Run CUDA gradient parity and small FP64 gradcheck, then compare forward/backward with PyTorch and matched Liger when eligible. | Verify dependency-aware gradients and report separate latency and peak temporary memory for forward and backward. | 2–3 days |
| 9 | Existing synthetic decoder check provides wiring evidence | Register a precise `torch.library` schema and FakeTensor/autograd behavior, then benchmark a same-input Llama-style decoder layer. | `opcheck`, gradient/compile parity, and measured tokens/s for matched eager/compiled or graph modes with stated model/layer shape. | 2–3 days |
| 10 | The L4 runtime preflight failed and SM75 has no native BF16 | On a separately approved route, check `ninja`, `nvcc`, device and Torch CUDA version with stderr preserved. Run the same protocol on an eligible device if available. | Readable preflight output and same-device FP16 and native BF16 result rows with independent baselines, or an explicit unavailable status. | ½–1 day |

PyTorch uses a custom operation's schema for mutation and aliasing, and `opcheck` validates registration independently of numerical gradient tests. [PyTorch custom operator documentation](https://docs.pytorch.org/docs/stable/library.html)

## Read-only source audit

Snapshot `afe140c`, before any complexity changes. Radon covers 31 tracked Python files. Lizard covers C/CUDA and JavaScript. Each tool counts its own language's decisions. The threshold is inclusive and applies to callable rows, with class containers excluded. Tests and release tooling appear for visibility. Product gates include benchmark, verification and showcase entry points.

| CC | Tool | File and starting line | Callable | Scope |
| ---: | --- | --- | --- | --- |
| 60 | Radon | `production/bench_roofline.py:230` | `parse_ncu` | product |
| 38 | Radon | `production/validate_colab.py:84` | `validate` | product |
| 36 | Radon | `production/compare_sm75.py:669` | `verify_report` | product |
| 33 | Radon | `production/bench_roofline.py:861` | `run_timings` | product |
| 33 | Lizard | `windows/rmsnorm_win_fp16.cu:46` | `main` | product |
| 30 | Radon | `production/compare_sm75.py:960` | `main` | product |
| 30 | Radon | `showcase/build_crossover.py:236` | `holdout_results` | product |
| 27 | Lizard | `src/rmsnorm.cu:53` | `main` | product |
| 26 | Lizard | `production/kernel_candidate.cu:162` | `residual_rms_candidate` | product |
| 25 | Radon | `production/bench_roofline.py:1117` | `main` | product |
| 25 | Radon | `production/compare_sm75.py:623` | `validate_parity_records` | product |
| 24 | Radon | `showcase/build_warp.py:26` | `results` | product |
| 23 | Radon | `production/compare_sm75.py:171` | `reference` | product |
| 22 | Radon | `showcase/build_crossover.py:41` | `distributions` | product |
| 21 | Radon | `production/bench_roofline.py:641` | `optional_arms` | product |
| 20 | Radon | `production/compare_sm75.py:318` | `check_toolchain` | product |
| 19 | Radon | `production/bench_roofline.py:436` | `require_toolchain` | product |
| 19 | Radon | `production/compare_sm75.py:242` | `validate_records` | product |
| 18 | Lizard | `production/kernel.cu:49` | `residual_rms` | product |
| 18 | Radon | `production/validate_colab.py:44` | `parity_records` | product |
| 17 | Radon | `app.py:138` | `compare_runs` | product |
| 17 | Radon | `production/bench_roofline.py:613` | `optional_backend_error` | product |
| 17 | Radon | `production/training.py:25` | `_validate_forward` | product |
| 17 | Radon | `showcase/build.py:49` | `measured_payload` | product |
| 16 | Radon | `windows/summarize.py:17` | `read_capture` | product |
| 15 | Radon | `.github/ci/stage_pages.py:58` | `main` | release tooling |
| 15 | Radon | `production/compare_sm75.py:288` | `validate_runtime` | product |
| 15 | Radon | `production/validate_colab.py:65` | `evidence_lines` | product |
| 15 | Radon | `showcase/build.py:19` | `benchmark_payload` | product |
| 14 | Radon | `showcase/build_crossover.py:289` | `render_holdout` | product |
| 14 | Radon | `tests/test_colab_native.py:65` | `ColabNativeTest.test_offline_receipt_recomputes_raw_rows_and_requires_changed_input_probe` | test |
| 14 | Radon | `tests/test_compare_sm75.py:755` | `ProtocolOrchestrationTest.test_all_parity_precedes_any_timing_and_matrix_is_complete` | test |
| 13 | Radon | `production/bench_roofline.py:200` | `ncu_kernel_identity` | product |
| 13 | Radon | `production/bench_roofline.py:401` | `require_device` | product |
| 13 | Radon | `production/compare_colab_native.py:139` | `verify_report` | product |
| 13 | Radon | `production/compare_sm75.py:537` | `check_parity` | product |
| 12 | Radon | `production/bench_roofline.py:373` | `command` | product |
| 12 | Radon | `production/bench_roofline.py:993` | `run_profiles` | product |
| 12 | Radon | `production/colab_l4_preflight.py:55` | `probe` | product |
| 12 | Radon | `production/compare_sm75.py:643` | `_matches_receipt_value` | product |
| 12 | Radon | `production/package_colab.py:81` | `main` | product |
| 11 | Radon | `app.py:51` | `read_samples` | product |
| 11 | Radon | `production/compare.py:58` | `extension_nvcc` | product |
| 11 | Radon | `production/compare.py:119` | `validate_records` | product |
| 11 | Radon | `production/compare_sm75.py:561` | `run_protocol` | product |
| 11 | Radon | `production/training.py:119` | `_inference_cuda` | product |
| 11 | Radon | `tests/test_kernel_candidate.py:32` | `CandidateCudaTest.setUpClass` | test |
| 11 | Radon | `tests/test_kernel_candidate.py:114` | `CandidateCudaTest.test_seeded_fp16_adversarial_parity_and_deterministic_repeat` | test |
| 11 | Radon | `windows/summarize.py:47` | `summarize` | product |

The audit found 49 callable rows at CC ≥ 11, including 45 Radon rows and four Lizard rows. Lizard returned 127 callables overall. Radon MI rates three files C and one B. The remainder are A. LLOC counts logical lines, SLOC excludes comments and blank lines, and Radon reports single-comment lines separately.

| Python file | MI | Rank | LOC | LLOC | SLOC | Comments | Multiline | Blank | Single comments |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `production/bench_roofline.py` | 0.00 | C | 1185 | 894 | 1067 | 7 | 0 | 106 | 12 |
| `production/compare_sm75.py` | 0.00 | C | 1039 | 711 | 880 | 14 | 4 | 126 | 29 |
| `tests/test_compare_sm75.py` | 0.00 | C | 1189 | 961 | 1015 | 7 | 4 | 163 | 7 |
| `tests/test_bench_roofline.py` | 12.42 | B | 517 | 387 | 470 | 0 | 0 | 47 | 0 |
| `production/compare_colab_native.py` | 20.86 | A | 240 | 192 | 208 | 0 | 0 | 31 | 1 |
| `tests/test_training.py` | 22.24 | A | 255 | 203 | 222 | 0 | 0 | 32 | 1 |
| `showcase/build_crossover.py` | 22.69 | A | 388 | 146 | 358 | 1 | 0 | 28 | 2 |
| `production/validate_colab.py` | 27.16 | A | 153 | 119 | 133 | 1 | 0 | 18 | 2 |
| `production/compare.py` | 27.27 | A | 276 | 210 | 234 | 3 | 0 | 38 | 4 |
| `tests/test_production.py` | 30.94 | A | 218 | 177 | 195 | 1 | 0 | 20 | 3 |
| `app.py` | 33.32 | A | 215 | 152 | 185 | 4 | 0 | 24 | 6 |
| `tests/test_kernel_candidate.py` | 33.88 | A | 238 | 198 | 208 | 7 | 0 | 26 | 4 |
| `showcase/build.py` | 37.16 | A | 131 | 109 | 118 | 2 | 0 | 12 | 1 |
| `tests/test_colab_native.py` | 38.00 | A | 107 | 93 | 99 | 0 | 0 | 8 | 0 |
| `production/colab_l4_preflight.py` | 38.08 | A | 173 | 138 | 148 | 1 | 0 | 23 | 2 |
| `windows/summarize.py` | 38.57 | A | 76 | 64 | 68 | 0 | 0 | 7 | 1 |
| `tests/test_comparison.py` | 43.11 | A | 80 | 67 | 71 | 0 | 0 | 8 | 1 |
| `production/training.py` | 44.61 | A | 178 | 129 | 123 | 2 | 9 | 40 | 6 |
| `showcase/build_warp.py` | 46.68 | A | 153 | 52 | 141 | 1 | 0 | 10 | 2 |
| `production/package_colab.py` | 49.07 | A | 111 | 35 | 97 | 0 | 0 | 13 | 1 |
| `.github/ci/stage_pages.py` | 49.22 | A | 99 | 56 | 86 | 1 | 0 | 11 | 2 |
| `.github/ci/test_stage_pages.py` | 49.87 | A | 57 | 46 | 45 | 0 | 0 | 11 | 1 |
| `tests/test_crossover_showcase.py` | 50.58 | A | 61 | 53 | 52 | 1 | 0 | 8 | 1 |
| `tests/test_colab_l4_preflight.py` | 53.03 | A | 65 | 47 | 59 | 0 | 0 | 6 | 0 |
| `tests/test_windows_capture.py` | 53.06 | A | 31 | 26 | 26 | 0 | 0 | 5 | 0 |
| `tests/test_showcase.py` | 56.28 | A | 67 | 56 | 55 | 2 | 0 | 10 | 2 |
| `showcase/prepare_colab.py` | 58.94 | A | 87 | 25 | 76 | 0 | 0 | 10 | 1 |
| `tests/test_workflow.py` | 59.33 | A | 70 | 42 | 63 | 1 | 0 | 6 | 1 |
| `tests/test_colab_payload.py` | 59.88 | A | 33 | 28 | 29 | 0 | 0 | 3 | 1 |
| `tests/test_warp_showcase.py` | 65.59 | A | 36 | 31 | 30 | 1 | 0 | 5 | 1 |
| `tests/test_app.py` | 100.00 | A | 8 | 5 | 5 | 0 | 0 | 3 | 0 |
| **Totals** | | | **7536** | **5452** | **6566** | **57** | **17** | **858** | **95** |

### Tracked physical LOC by role

Counts include comments and whitespace. The role assignment is fixed for before/after comparison. Documentation includes repository metadata. Generated exhibit HTML is tracked separately so regeneration does not obscure source reductions.

| Role | Files | Physical text LOC |
| --- | ---: | ---: |
| Product source including CUDA, application and exhibit generators | 24 | 5,479 |
| Test source | 18 | 3,130 |
| Documentation and repository metadata | 16 | 423 |
| Archived evidence | 27 | 3,382 |
| Archived UX reports and screenshot digests | 6 | 41,370 |
| CI, publishing and UX tooling | 22 | 1,081 |
| Generated showcase HTML | 5 | 507 |
| Binary screenshots | 5 | 0 |
| **Total** | **123** | **55,372** |

The 5,479 product lines include 770 physical lines across five CUDA translation units, including host bindings and native benchmark drivers. The other 4,709 are application, benchmark and showcase support and other non-CUDA source. Within that subtotal, `production/bench_roofline.py` and `production/compare_sm75.py` contribute 2,224 physical lines. Use this source split for net reductions and report CUDA separately from the benchmark/tooling portion. An exact device-function-only count requires a separate, fixed definition.

## Consolidation measurement

This follow-up compares the T4 benchmark release before runner consolidation,
`a7bd2f8`, with the two-device results at `787d756`. The standalone vLLM
candidate `b184d0e` has a separate column because it still needs CUDA
compilation and physical T4 validation.

| Tracked scope | Before consolidation | Two-device release | Standalone vLLM candidate |
| --- | ---: | ---: | ---: |
| Kernel and C++ reference physical LOC | 792 | 792 | 792 |
| Project-owned harness physical LOC | 3,439 | 1,869 | 2,185 |
| Vendored upstream vLLM code LOC | 0 | 0 | 891 |
| Maximum Radon CC in active Python source | 38 | 10 | 10 |
| Radon blocks above CC 10 | 38 | 0 | 0 |

The merged release has **45.65% fewer** project-owned harness lines on this
baseline. The staged comparator adds 31 runner lines and 285 lines of Python
validation and C++ binding code. Even with upstream files counted separately,
that candidate has **36.46% fewer** project-owned harness lines, short of the
40% reduction target. The 891 upstream lines are additional checkout volume.
Prior results and archived evidence are excluded from each source count.

To repeat the line counts, enumerate tracked files with
`git ls-tree -r --name-only REV -- production bench windows src fused_rmsnorm_cuda`
and count physical lines from `git show REV:PATH`. The kernel scope is
`.cu` and `.hpp` across those directories, excluding vendored vLLM. The
harness scope is Python under `production`, `windows` and `bench`, the
vLLM C++ binding when present, and decoded notebook code cells. The package
interface and tests have separate responsibilities. Upstream code excludes
license and manifest text. Radon 6.0.1 used
`radon cc -j -s app.py production windows showcase .github/ci` with
`fused_rmsnorm_cuda` and the vLLM helper added where present. Counts include
class blocks and their methods.
