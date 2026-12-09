# Benchmark explorer implementation receipt

## Scope and acceptance plan

- Verify the parent worktree at `d4b868c22af5c9db5466316b79a473cce7381f5c` and check the [mapper brief](user-job.md) and both baseline PNG dimensions before editing.
- Exercise the new file URL with Playwright first. Implement the build-time evidence join and the measured view, then exercise missingness, recovery, and offline Pages staging.
- Verify screenshots at 1440 × 900 and 390 × 844, keyboard access through the evidence CSV, focus, reduced motion, and axe. Leave the independent captures and review to the verifier.

[Capture baseline and map evidence](t3-thread://v2/f063e254-81ca-447d-a5bc-967c0f5354b8/thread:delegated-task:command%3Amcp%3A25c4b6bc-4b53-41e2-948e-c9f69af643b6%3Adelegate-task%3Accfe2636-ca83-4611-9961-0c927783a7af) · [Build the local RMSNorm comparison workflow](t3-thread://v2/f063e254-81ca-447d-a5bc-967c0f5354b8/thread:delegated-task:command%3Amcp%3A25c4b6bc-4b53-41e2-948e-c9f69af643b6%3Adelegate-task%3A539ba04d-8296-45c2-be62-1c9a8076bbfc)

## Build decisions

- [Explorer entry](../../showcase/explorer.html) loads the requested Tesla T4 FP16 4096 × 8192 eager comparison. The mapper's proposed 1 × 4096 shape is also available. The [generator](../../showcase/build_explorer.py) binds the completed physical capture and joins the summary and parity rows by case, rows, width, mode and method within that capture. It checks sample resolution and arm parity and rejects timings for excluded identities. A local raw-event check independently matched the displayed p50, p95 and median paired ratios for all 20 comparisons.
- The RTX 2070 device option points to an observed device and reports the missing matched framework comparison. The limitations link directly to the custom split/fused crossover. The separate DRAM profiles appear only for the matching eager shape and retain their own scope and counter exports.
- The [Pages index](../../.github/ci/pages-index.html) lands on the same explorer. [Pages staging](../../.github/ci/stage_pages.py) allowlists the browser files and directly linked evidence. The disclosure includes the timing runner and Nsight reproduction commands inline.
- The design uses visible native inputs and focus from UI UX Pro Max at `7f69fed6a2717900085f1bc3b263721f8ba025e2` and task-first hierarchy and a batched visual pass from Impeccable at `cb56ed6c19a07329a9fa0cd4e657bee040156593`. No skill installer or script was run.

### Decision record for axe-core

Use `axe-core` 4.11.1 as a pinned development-only dependency so the requested named audit runs offline inside the same browser on the measured receipt and the missing result. Playwright alone can check the specific interactions and geometry but does not run the axe ruleset. The audit fails on serious or critical results. The browser bundle is HTML, CSS and vanilla JavaScript and carries zero npm dependencies.

## Local commands and outcomes

| Command | Result |
| --- | --- |
| `sips -g pixelWidth -g pixelHeight docs/product/artifacts/before-*.png` | Before captures verified at 1440 × 900 and 390 × 844 before edits. |
| `npm install --offline --ignore-scripts --no-audit --no-fund` | Installed cached Playwright 1.58.2 and axe-core 4.11.1 and wrote the lockfile. |
| `npm test -- --grep 'after:\|before:' --update-snapshots` | Red on both explorer checks with `ERR_FILE_NOT_FOUND`; both simulation screenshots passed. Before expectations are byte-identical to the mapper captures. |
| `python3 -B showcase/build_explorer.py` and `python3 -B showcase/build_explorer.py --check` | Generated the offline page and verified deterministic output. |
| `python3 -B .github/ci/stage_pages.py build/explorer-stage.btp0Id/site` | Staged and validated the local Pages package. |
| `EXPLORER_STAGE="$PWD/build/explorer-stage.btp0Id/site" npm test -- --update-snapshots` | 10 passed after correcting the error-state harness to use fresh local documents and explicit reduced-motion emulation. |
| `EXPLORER_STAGE="$PWD/build/explorer-stage.btp0Id/site" npm test` | 10 passed with snapshot comparisons enabled. |
| `python3 -B -m unittest discover -s tests -q` | 75 run, 5 skipped. |
| `python3 -B -m unittest discover -s .github/ci -p 'test_stage_pages.py' -q` | 2 passed. |
| `bash .github/ci/check-evidence.sh` | Passed, including archived exhibit and receipt checks. |
| `git diff --check` | Passed. |

[Playwright spec](../../tests/explorer/explorer.spec.cjs) · [Before and after expectations](../../tests/explorer/explorer.spec.cjs-snapshots/) · [Desktop workflow trace](../../build/explorer-test-results/explorer-after-same-run-ti-8d246-rity-and-accessible-receipt-desktop/trace.zip) · [Phone workflow trace](../../build/explorer-test-results/explorer-after-same-run-ti-8d246-rity-and-accessible-receipt-phone/trace.zip)

Browser checks ran in installed Chrome 158 on macOS, with offline contexts and local file URLs. They found zero serious or critical axe violations in both tested states at both viewports. Snapshot expectations are macOS Chrome renders. GPU evidence comes from the committed captures. No new hardware timings or page performance measurements were taken.

## Crew and skill record

| Role and provider | Thread and handoff |
| --- | --- |
| Coordinator · Codex gpt-6.2-sol | [CUDA \| Product redesign crew (benchmark explorer)](t3-thread://v2/f063e254-81ca-447d-a5bc-967c0f5354b8/mcp:5305337c-95bc-4764-addb-038ba9bbda74) assigned file ownership and ran separate baseline and initial browser checks. |
| Initial mapper · Codex gpt-6.2-sol | [Map baseline workflow and benchmark receipts](t3-thread://v2/f063e254-81ca-447d-a5bc-967c0f5354b8/thread:delegated-task:command%3Amcp%3A25c4b6bc-4b53-41e2-948e-c9f69af643b6%3Adelegate-task%3Aa1890de5-5102-4e83-8e4e-26793b7b41c5) was interrupted before delivering baseline artifacts. |
| Restarted mapper · Codex gpt-6.2-sol | [Capture baseline and map evidence](t3-thread://v2/f063e254-81ca-447d-a5bc-967c0f5354b8/thread:delegated-task:command%3Amcp%3A25c4b6bc-4b53-41e2-948e-c9f69af643b6%3Adelegate-task%3Accfe2636-ca83-4611-9961-0c927783a7af) delivered [user-job.md](user-job.md) and the [desktop](artifacts/before-desktop.png) and [phone](artifacts/before-phone.png) captures before editing. |
| Initial builder · Codex gpt-6.2-sol | [Build the local RMSNorm comparison workflow](t3-thread://v2/f063e254-81ca-447d-a5bc-967c0f5354b8/thread:delegated-task:command%3Amcp%3A25c4b6bc-4b53-41e2-948e-c9f69af643b6%3Adelegate-task%3A539ba04d-8296-45c2-be62-1c9a8076bbfc) delivered the offline entry, local Pages package, snapshots and Playwright traces. |
| Fresh blind review · claudeAgent claude-sonnet-5-5 | [Try the inference comparison from the default page](t3-thread://v2/f063e254-81ca-447d-a5bc-967c0f5354b8/thread:delegated-task:command%3Amcp%3A25c4b6bc-4b53-41e2-948e-c9f69af643b6%3Adelegate-task%3A8719fc45-0cd7-42bc-8308-be23cd667230) completed the default eager, graph and unmeasured flows in offline Playwright Chrome. Found parity and conditions, raw links, reproduction and the documented regressions. |
| Revision builder · Codex gpt-6.2-sol | [Address blind review in the comparison workflow](t3-thread://v2/f063e254-81ca-447d-a5bc-967c0f5354b8/thread:delegated-task:command%3Amcp%3A25c4b6bc-4b53-41e2-948e-c9f69af643b6%3Adelegate-task%3Aea68e553-2915-44d1-9d73-203b57ac29a1) hands the revised offline entry and checks to the coordinator for final independent screenshots and trace. |

- Superpowers at checkout revision `0722921d5542fc593105c27bd52630babd8b8c2a` under `~/.codex/.tmp/plugins/plugins/superpowers`. The initial builder opened `skills/writing-plans/SKILL.md`, `skills/test-driven-development/SKILL.md` and `skills/test-driven-development/writing-good-tests.md`. The coordinator also opened `skills/requesting-code-review/SKILL.md` and `skills/verification-before-completion/SKILL.md`. The crew defined the offline acceptance flow before implementation, reproduced the initial missing entry in Playwright, and reserved an independent browser review.
- UI UX Pro Max at `7f69fed6a2717900085f1bc3b263721f8ba025e2`. The crew consulted `README.md`, `.claude/skills/ui-ux-pro-max/SKILL.md`, and `.claude/skills/ui-ux-pro-max/references/quick-reference.md`. The explorer uses native labeled controls, visible focus, 44 px interactive targets and text for measured state.
- Impeccable 4.3.1 at `cb56ed6c19a07329a9fa0cd4e657bee040156593`. The crew consulted `README.md`, `.agent/skills/impeccable/SKILL.md` and its `reference/{new-work,operate,critique,craft-floor}.md` guidance. The operation starts with a usable comparison and keeps raw proofs one click away. The blind critique led to the revision below.
- The crew read the pinned design guidance without installers or skill scripts. Taste and Emil Kowalski’s skills were unused.

The [mapper’s field references](user-job.md#field-patterns) informed two interactions. Nsight Compute’s launch-scoped metrics informed the unit-labeled latency table, nearby conditions and separately scoped DRAM details. MLPerf Datacenter’s result filters and change log informed measured selection, a single comparable baseline, and specific reasons for unavailable and excluded arms.

## Blind review revision

The fresh reviewer described the initial explorer as “mostly a report with a selector on top.” Parity and conditions required opening the receipt, 340 of 360 possible filter combinations lacked matched runs, the lowest gains required sweeping the controls, and recovery dropped the chosen shape and mode. The URL omitted selection and the packed kernel name needed an explanation. The explorer now shows parity with both tolerances and run conditions by the latency table, with raw receipts and supplementary evidence in one disclosure. The measured matrix reports a scoped range of **1.400×–4.061×** across 20 pairs, with its minimum at **128 × 8192 in CUDA graph mode**. Each cell selects the exact row and focuses its result. The dropdowns group unmeasured choices, recovery retains the shape and mode while restoring T4 FP16 PyTorch, and the URL query restores valid choices on reload. The introduction to Packed CUDA explains that it fuses add and RMSNorm into one vectorized kernel. The raw protocol link still opens Markdown locally. Reproduction commands are readable inline.

| Revised check | Result |
| --- | --- |
| `python3 -B showcase/build_explorer.py` and `python3 -B showcase/build_explorer.py --check` | Rebuilt successfully. Staging now runs the same drift check before copying. A temporary fixture with stale generated HTML failed before creating a stage destination. |
| `python3 -B .github/ci/stage_pages.py build/explorer-revision.wvutYk/site` | Passed. |
| `EXPLORER_STAGE="$PWD/build/explorer-revision.wvutYk/site" npm test -- --grep 'after:' --update-snapshots` | Refreshed only the two after snapshots. The initial native-select key sequence failed in the macOS Chrome harness. The final test uses only keyboard events through the measured shape table, selected result, receipt and CSV. Both before images compare byte-for-byte to the mapper assets. |
| `EXPLORER_STAGE="$PWD/build/explorer-revision.wvutYk/site" npm test` | 12 passed with snapshot updates disabled. Includes keyboard completion, scoped matrix selection and URL reload, unmeasured recovery, reduced motion, axe and phone width checks. |
| `python3 -B -m unittest discover -s tests -q` | 75 run, 5 skipped. |
| `python3 -B -m unittest discover -s .github/ci -p 'test_stage_pages.py' -q` and `bash .github/ci/check-evidence.sh` | Passed. |
| Radon 6.0.1 `cc -n C -s app.py fused_rmsnorm_cuda production windows showcase .github/ci` | No blocks above 10. Used the existing local package via `PYTHONPATH`. Explorer generator maximum 8 and Pages staging maximum 10. |
| Independent calculation from raw CUDA events | All 20 displayed p50/p95 pairs matched the nearest rank `ceil(p × n / 100)` with one-based indexing. All 20 displayed paired ratios matched the midpoint median of the 120 within-round ratios. |

[Revised desktop snapshot](../../tests/explorer/explorer.spec.cjs-snapshots/after-desktop-darwin.png) · [Revised phone snapshot](../../tests/explorer/explorer.spec.cjs-snapshots/after-phone-darwin.png) · [Desktop keyboard trace](../../build/explorer-test-results/explorer-after-same-run-ti-8d246-rity-and-accessible-receipt-desktop/trace.zip) · [Phone keyboard trace](../../build/explorer-test-results/explorer-after-same-run-ti-8d246-rity-and-accessible-receipt-phone/trace.zip)

The traces above are from the builder’s run. Final curated screenshots and trace belong to the independent verifier. The test configuration uses installed Chrome and macOS snapshot baselines. Page speed was unmeasured.

## Independent final verification

| Role and provider | Thread and handoff |
| --- | --- |
| Final verifier · claudeAgent claude-opus-5-5 | [Independently verify the final benchmark explorer](t3-thread://v2/f063e254-81ca-447d-a5bc-967c0f5354b8/thread:delegated-task:command%3Amcp%3A25c4b6bc-4b53-41e2-948e-c9f69af643b6%3Adelegate-task%3A7290c3c6-9af8-4c50-98e1-3da6453289fc) (task `7290c3c6-9af8-4c50-98e1-3da6453289fc`, parent `mcp:5305337c-95bc-4764-addb-038ba9bbda74`). I got the IDs from `t3_thread_list` and edited only the owned docs and artifacts. |

**Outcome: no blockers.** The full method, findings and friction are in [verification.md](verification.md).

- Captures and traces: [desktop](artifacts/after-desktop.png) (1440 × 900) · [phone](artifacts/after-phone.png) (390 × 844) · [desktop trace](artifacts/after-desktop-workflow-trace.zip) · [phone trace](artifacts/after-phone-workflow-trace.zip). Each viewport size was confirmed in the page before capture. The curated traces linked here reflect the implementation follow-up.
- `build_explorer.py --check` passed. Staging to a scratch directory passed. The Playwright suite passed 12/12 with snapshot updates disabled. The independent browser script passed 54/54 at both viewports, with zero serious or critical axe results, no overflow, no motion under reduce, keyboard-only completion through the CSV download, shape and mode preserved on recovery, and no network requests. The unit tests ran 75 with 5 skipped. The staging tests passed 2/2, `check-evidence.sh` passed and `git diff --check` passed.
- Recompute from `timings.csv`: all 20 p50/p95 pairs matched nearest rank. All 20 paired ratios matched the committed midpoint median (`statistics.median`).
- All six priority findings from the blind review are resolved. The phone gain-range summary still requires scrolling.

## Evidence panel follow-up

The implementer labeled the three whole-capture links, added CSV filtering guidance, and replaced the raw README link with the exact inline Nsight commands alongside the runner commands. Pages staging dropped the T4 README. The verifier's original browser script passed 54/54 when rerun by the implementer. The original PNGs matched both the rerun and the existing Playwright expectations byte-for-byte. The refreshed archives were scanned after decompression and loaded with Playwright's trace tooling. See the [verification commands and results](verification.md#implementation-follow-up).
