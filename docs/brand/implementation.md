# Benchmark explorer implementation

1. Keep the native filter and deep-link workflow. Put the comparison and its measurements first.
2. Plot only the committed Nsight counter summary and scope the plot to the matching selection. Verify the direct-file interaction and the no-profile state.
3. Stage the brand and explorer assets explicitly. Verify navigation, keyboard focus, contrast, and desktop and phone layouts locally.

## Evidence and scope

The comparison retains the existing generated payload from the committed Tesla T4 receipt, invocation, timing summary, parity and eligibility records. The payload is byte-identical to iteration 1, with SHA-256 `61005d3d6966ba9dd488b1bf85f511b5d376c1325a6b37101087ecc2b9c0f1f5`. The default **1.894×** is the midpoint median of 120 paired PyTorch / packed CUDA latency ratios for FP16 4096 × 8192 eager in one timing process. The individual p50 and p95 estimates use nearest rank.

The DRAM plot uses the three committed rows in `ncu/summary.json`. Each line runs from zero to the reported share of the nominal 320 GB/s peak. The labeled endpoints are original fused **240.31 GB/s**, shuffle **253.70 GB/s**, and Packed CUDA **269.00 GB/s**. The independent **84.06%** readout is the packed CUDA endpoint. Nsight measured one eager custom-kernel execution per variant for **Tesla T4, FP16, 4096 × 8192**, with ECC enabled. The rates divide measured DRAM read plus write bytes by active kernel time. The plot measures bandwidth against a nominal ceiling. Achieved occupancy, arithmetic intensity and full-model throughput are outside this evidence. The profiler readout clears when the matched comparison selection changes.

The explorer keeps native selects, query-string options, focus recovery, case-specific receipt links and the earlier exhibits. The comparison matrix keeps the exact 20 ratios and marks its lowest ratio in text as well as with color. The archive and simulation links open the historical exhibits with their audited styling and generated evidence intact. The explorer groups their links under Earlier exhibits.

The drafting grid, overlapping instrument panel and first-screen controls take cues from the coordinator's browser review of Kubik, Crema and FlowCraft. The chart geometry comes from the checked-in measurements.

## Design references

- UI UX Pro Max `7f69fed6a2717900085f1bc3b263721f8ba025e2`. Read `README.md`, `.claude/skills/ui-ux-pro-max/SKILL.md` and `.claude/skills/ui-ux-pro-max/references/quick-reference.md`. Kept native controls, visible focus, 44 px targets and measurable labels for every plotted endpoint.
- Impeccable `cb56ed6c19a07329a9fa0cd4e657bee040156593`. Read `README.md`, `.agent/skills/impeccable/SKILL.md`, `.agent/skills/impeccable/reference/operate.md` and `.agent/skills/impeccable/reference/craft-floor.md`. Kept the task in the hero, used fixed semantic states, and inspected desktop and phone renders.
- Superpowers `0722921d5542fc593105c27bd52630babd8b8c2a`. Read local `skills/writing-plans/SKILL.md` and `skills/test-driven-development/SKILL.md`. Defined the scope acceptance check before implementation and added regression coverage across shape, mode, baseline and recovery transitions.

## Routes

The file-based explorer links directly to `showcase/brand/index.html`. Pages stages that source file, the font files and licenses, both motion files, the shared stylesheet and the mark assets explicitly. The staged `brand/index.html` entry redirects to the same guide using a relative URL. Both paths work within a repository-prefixed Pages deployment. The local stage uses files throughout and needs no listening port.

## Local verification

- `python3 -B showcase/build_explorer.py` regenerated the explorer, and `python3 -B showcase/build_explorer.py --check` matched it byte-for-byte.
- `python3 -B .github/ci/stage_pages.py build/iter2-pages.FTHecA/site` staged the explorer and guide. The Nsight command block matched the committed capture README in the source and stage.
- `python3 -B -m unittest discover -s .github/ci -p 'test_stage_pages.py' -q` passed both staging tests.
- `EXPLORER_STAGE=build/iter2-pages.FTHecA/site npm test -- --update-snapshots=none --output=build/iter2-pages.FTHecA/test-results` passed all 20 checks across desktop and phone using local Chrome, including selected option width, delayed initialization, clean page console, direct and staged brand navigation, and axe landmark and serious/critical checks. The local run log is `build/iter2-playwright-last.log`.
- `python3 -B -m unittest discover -s tests -q` ran 75 tests, with 15 skipped in this local environment. `bash .github/ci/check-evidence.sh` passed.
- Ruff formatting and selected lint checks passed, and Radon returned no functions above the repository's CC 10 ceiling. Local strict mypy was unavailable.
- Only the two explorer `after` PNGs were refreshed in [the Playwright baseline directory](../../tests/explorer/explorer.spec.cjs-snapshots). The `before` PNGs, iteration-1 artifacts, historical exhibits, and measurement inputs match the baseline.

The first phone viewport shows all five filters, the paired result, both p50/p95 rows, and the evidence disclosure. The separate DRAM plot sits below the comparison on phone. No new CUDA run was used. The explorer browser suite is repo-local; the existing hosted browser job audits historical exhibits. Independent critique is the next acceptance step.

## Crew and fresh review

| Role | Engine | T3 delegation UUID (thread ID suffix) |
| --- | --- | --- |
| Explorer implementation and Pages staging | Codex (GPT-6.2 Sol) | `75e6bcc2-2f4d-4faf-afb5-5f59d0da41e5` |
| Brand identity and guide | Claude Opus 5.5 | `a1b0b958-22e3-4686-9f06-3bddb1496eb5` |
| Motion and reduced-motion review | Claude Sonnet 5.5 | `4b9424ab-8dd2-4d51-8b39-ad86cdf8bfd7` |
| Independent critique and captures | Gemini 4 Neon | `1aeed0ac-5ed0-4238-a0fc-05b80ed1edae`, `816e64fe-77ef-41e2-a91e-99b64dff5a9b` |
| Fresh visitor review | Claude Sonnet 5.5 | `dcf8c2e3-0525-4cab-a748-e58e91bab4d9` |

The fresh reviewer confirmed the default result, scoped profiler plot, selection changes, recovery, receipt access and brand navigation at both viewport sizes. Follow-up changes gave CUDA graph more horizontal space, placed greater emphasis on the paired result, muted the empty profiler panel, explained the timing denominators, clarified unavailable baseline and parity text, and added an affordance to the heatmap cells. A geometry check measures the selected CUDA graph label against the control's text area. The guide labels its chart and type treatments as specimens and links to the explorer for measured values. The phone mark leader was visually checked at 390 px. The “lane gap” label moves slightly upward to clear the cyan lane.

The critique also found a first-paint race and a missing banner landmark. The deferred explorer script now blocks the first render in Chromium until its embedded data has been applied. The default and query-string selection share one renderer. A deliberate 350 ms script delay verifies that contentful paint follows initialization at both test sizes. The banner and skip link give the masthead and controls landmarks and a keyboard shortcut. The shared stylesheet remains a single file for both routes.

The route checks observe the browser console before injecting axe. This isolates normal file loading from axe’s stylesheet request, which Chrome rejects on file URLs.
