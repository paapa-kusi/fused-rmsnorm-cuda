# Benchmark explorer final verification

Independent verifier: claudeAgent `claude-opus-5-5`, run on 2026-12-07 against the uncommitted `redesign/benchmark-explorer` worktree at `d4b868c22af5c9db5466316b79a473cce7381f5c`. I edited only this file, [receipts.md](receipts.md) and the four `after-*` files in [artifacts](artifacts/). I left the app, tests, baselines, `evidence/` and the pipelines unchanged.

**Verdict: no blockers.** The default entry is now a comparison workflow rather than a report. All checks below passed. Four low-severity issues remain and none blocks a local merge decision.

## Captures and traces

The viewport was checked as `innerWidth × innerHeight` inside the page before each capture. Both captures used device scale factor 1, an offline context and reduced motion.

| Artifact | Size | Notes |
| --- | --- | --- |
| [after-desktop.png](artifacts/after-desktop.png) | 1440 × 900 | Default file URL, first viewport. |
| [after-phone.png](artifacts/after-phone.png) | 390 × 844 | Default file URL, first viewport. |
| [after-desktop-workflow-trace.zip](artifacts/after-desktop-workflow-trace.zip) | Desktop | Real Playwright trace of the core workflow, refreshed during the implementation follow-up below. Open with `npx playwright show-trace`. |
| [after-phone-workflow-trace.zip](artifacts/after-phone-workflow-trace.zip) | Phone | Same refreshed workflow on the phone viewport. |

Each trace opens the default URL, then uses the keyboard only to tab through the filters, open **Compare shapes**, reach the lowest-gain cell, select it, open **Evidence and reproduction** and download the raw CSV. It then reloads, switches the mode to graph and the baseline to vLLM, and recovers. The refreshed archives use neutral local paths.

## Commands and results

| Command | Result |
| --- | --- |
| `python3 -B showcase/build_explorer.py --check` | Exit 0. The generated HTML is current. |
| `python3 -B .github/ci/stage_pages.py <scratchpad>/stage/site` | Exit 0. The staged tree was written outside the repository. |
| `EXPLORER_STAGE=<scratchpad>/stage/site npx playwright test --output <scratchpad>/pw-results` | **12 passed** (14.4 s), desktop and phone, with snapshot updates disabled. The tracked snapshots were unchanged. The builder's `build/explorer-test-results` traces were not overwritten. |
| `node <scratchpad>/verify.cjs <repo> <stage> docs/product/artifacts` | **54/54 PASS** (27 per viewport). This is the independent script that produced the captures and traces. |
| `node <scratchpad>/targets.cjs <repo>` | With every disclosure open, there was 0 px horizontal overflow at both widths and no visible control under 44 px tall. |
| `python3 -I <scratchpad>/recompute.py <repo>` | All 20 p50/p95 pairs matched nearest rank exactly. All 20 ratios matched the midpoint median. See the note on ratio convention below. |
| `python3 -B -m unittest discover -s tests -q` | 75 ran, OK, 5 skipped. |
| `python3 -B -m unittest discover -s .github/ci -p 'test_stage_pages.py' -q` | 2 ran, OK. |
| `bash .github/ci/check-evidence.sh` | Exit 0. |
| `git diff --check` | Exit 0. |

The environment was macOS with installed Chrome through Playwright 1.58.2 and axe-core 4.11.1, Node 23.6.1, and offline contexts with `file://` URLs. No requests left `file:` or `data:`. No GPU timings or page-speed measurements were taken. All latency figures come from the committed T4 capture.

## Checked behavior (both viewports)

- **Default.** Status reads `Measured · Tesla T4 · FP16 · 4096 × 8192 · Eager · PyTorch`. The ratio is **1.894×**. PyTorch p50/p95 is 2,226.176 / 2,246.720 µs and packed is 1,175.616 / 1,187.872 µs.
- **Before the disclosure is opened.** Parity PASS, the residual tolerance (atol 0 · rtol 0), the normalized tolerance (FP64 reference, atol 0.002 · rtol 0.001) and the run conditions are all visible: SM75, driver 580.82.07, CUDA 13.0 / Torch 2.14.1+cu130, 4 MiB L2 / 16 MiB eviction and 120 matched rounds. The receipt stays closed.
- **One disclosure.** **Evidence and reproduction** holds the raw timing CSV (downloads as `timings.csv`), parity records, the run receipt, the protocol, the Nsight scope and the inline reproduction commands. For any selection other than 4096 × 8192 eager, the profiler section reads "No matching DRAM capture".
- **Graph mode and unmeasured baselines.** Switching 4096 × 8192 to graph shows 1.896×. Choosing vLLM shows `Not measured · vLLM was unrun in this capture.` and hides the measured values. **Return to measured comparison** restores `4096 × 8192 · CUDA graph · PyTorch` at 1.896× and moves focus to Baseline. Shape and mode are preserved.
- **Where the gain narrows.** The collapsed **Compare shapes** summary reads `1.400×–4.061× · Lowest at 128 × 8192, CUDA graph`. Selecting a matrix cell by keyboard sets the exact row and focuses the in-viewport status. The URL keeps the selection on reload; the suite verified this and I did not repeat it.
- **Keyboard and focus.** The tab order is Device, Shape, Precision, Execution mode, Baseline, then Compare shapes, each with a solid outline. The whole workflow through the CSV download completes using only the keyboard.
- **States.** Loading, empty and malformed bundles each keep a recovery link (suite test). Axe reported zero serious or critical violations on the default and unmeasured states. Under `prefers-reduced-motion: reduce`, no element has an animation or a non-zero transition. There was no overflow and no page errors.
- **Staged Pages.** The staged `index.html` meta-refreshes to `showcase/explorer.html`, which shows the same 1.894× default. Every `href` in the staged explorer resolves to a staged file.

## Data joins and recomputation

The generator joins `summary.csv` and `parity.jsonl` on case, rows, width, mode and method within one completed physical FP16 receipt. It rejects excluded methods, unresolved samples and parity failures. I recomputed each value independently from `timings.csv` (12,000 resolved events, 120 matched rounds per arm and cell):

- p50/p95 latency used the committed nearest-rank rule, `sorted[ceil(p·n/100) − 1]` (`production/bench_roofline.py:180`). It matched all 20 pairs exactly.
- Paired ratios matched the committed summary values and `statistics.median` of the 120 within-round PyTorch/packed ratios, the midpoint for even *n* used in `production/plot_roofline.py:37`. A nearest-rank median of the ratios would instead differ for 19 of 20 cells by up to 0.006× (1 × 4096 eager: 4.055× vs 4.061× displayed). The default 1.894× and the minimum 1.400× are the same under both rules. The display is correct. The capture README states that only the quantiles use nearest rank.
- The range 1.400×–4.061× and its minimum at 128 × 8192 graph agree with the recompute.

## Blind review priority findings

| Blind review finding | Status |
| --- | --- |
| Parity and conditions required opening the receipt | Resolved. Both sit beside the latency table. |
| 340 of 360 filter combinations lacked matched runs | Resolved. Unmeasured options are grouped under "Unmeasured comparison" with specific reasons, and a 20-cell measured matrix is provided. |
| Finding the lowest gains required sweeping the controls | Resolved. The range and minimum show on the collapsed summary, and each cell selects its exact row. |
| Recovery dropped the chosen shape and mode | Resolved and verified at both viewports. |
| The URL omitted the selection | Resolved. The query string restores the selection on reload (suite test). |
| "Packed" needed an explanation | Resolved. The explanatory sentence sits under the table. |

## Product assessment: comparison workflow or report?

It is now a **comparison workflow**. The baseline put measured results at y=1101 (phone) and y=821 (desktop) behind simulated data. In the revision, the measured answer, both latencies, parity and conditions all fit in the desktop first viewport (ratio at y=390). On phone the ratio is at y=511, and five filters plus the result are reachable without leaving the page. Changing shape or mode answers in place, and unmeasured choices explain themselves and recover.

Remaining friction, all low severity:

1. **Phone, low.** The "gain narrows" summary (**Compare shapes**, y=1115) sits below the 844 px fold. A phone user sees 1.894× without the 1.400×–4.061× context until they scroll.
2. **Evidence scope, low.** The receipt nav is labeled "Selected comparison evidence", but the raw CSV, parity file and receipt cover the whole capture rather than the selected cell. A reader must filter `timings.csv` by case and mode themselves.
3. **Pages links, low.** The staged T4 `README.md` (the "Full protocol and Nsight commands" target) links 8 files that are not staged: `backward-parity.json`, `candidate-ptxas.txt`, `decoder-parity.json`, `dram-roofline.png`, `invocation.json`, `latency.png`, `rounding-diagnostic.json` and `secondary-cell.py`. These links 404 on Pages. The explorer's own links all resolve. The builder disclosed this as "links intended for the full repository". On Pages the Markdown also renders as raw text.
4. **Receipt wording, low.** The builder receipt says the paired ratios matched with `ceil(p × n / 100)` ranking. They match the midpoint median instead (see above). The displayed numbers are correct, so this affects only the documentation.

## Implementation follow-up

The implementer resolved findings 2–4 after the independent review. The disclosure now labels the raw timing CSV, parity records and receipt as whole-capture files and explains how to filter the CSV. The exact Nsight commands from the committed T4 README appear beside the existing runner commands. Pages no longer stages the raw README. The receipt now distinguishes nearest-rank latency percentiles from midpoint medians of within-round ratios. The phone gain-range summary still requires scrolling.

The original independent findings above describe the pre-cleanup build. The implementer reran the verifier's original script on the cleaned-up staged build in offline Chrome and used those new traces. The original independent screenshots matched the rerun and the Playwright expected images byte-for-byte at both viewports.

For the commands below, `scratch=/tmp/rmsnorm-explorer-cleanup.Xy4IKb`. The verifier and geometry scripts were copied into that scratch directory. A temporary link to the installed Playwright dependencies let the scripts run from the staged tree. The link was removed after the browser runs.

| Command | Result |
| --- | --- |
| `python3 -B showcase/build_explorer.py` and `python3 -B showcase/build_explorer.py --check` | Both exited 0. |
| `python3 -B .github/ci/stage_pages.py "$scratch/final-site"` | Exit 0. |
| `EXPLORER_STAGE="$scratch/final-site" npm test -- --update-snapshots=none --output "$scratch/final-pw-results"` | 12 passed in 15.5 s. |
| `node "$scratch/verify.cjs" "$scratch/final-site" "$scratch/final-site" "$scratch/captures"` | 54/54 passed. Recorded both keyboard workflows and generated pixel-identical default screenshots. |
| `node "$scratch/targets.cjs" "$scratch/final-site"` | With both disclosures open, zero horizontal overflow and no visible controls under 44 px high at either viewport. |
| `python3 -B "$scratch/check_inline.py" "$scratch/final-site"` | Exact Nsight command block matched `git show HEAD:evidence/tesla-t4-colab-2026-12-06/README.md` in both source and staged HTML. The stage omitted the raw README. |
| `python3 -B "$scratch/audit_archives.py" "$scratch"` | 47 desktop entries and 45 phone entries. Four checkout-prefix occurrences per archive were replaced in trace metadata with `/tmp/rmsnorm-explorer`. The decompressed contents and entry metadata had zero matches for the original account, home or checkout path. CRC and SHA-1 checks passed. Hashed resources were preserved byte-for-byte. |
| `unzip -tq` on each curated archive and `node "$scratch/check_trace.cjs" docs/product/artifacts/*trace.zip` | Both ZIPs passed. Playwright 1.58.2's trace loader and snapshot renderer opened each ZIP, rendered 250 snapshot references across 125 actions, resolved CSS and a filmstrip JPEG, and found the `timings.csv` download. |
| `cmp` for each curated after PNG against the fresh capture and its Playwright expectation, and each before PNG against its expectation | All comparisons were byte-identical. |
| `python3 -B -m unittest discover -s tests -q` | 75 ran, 5 skipped. |
| `python3 -B -m unittest discover -s .github/ci -p 'test_stage_pages.py' -q` | 2 passed. |
| `bash .github/ci/check-evidence.sh` | Exit 0. |
| `git diff --exit-code HEAD -- evidence/` and `git diff --check` | Both exited 0. |
