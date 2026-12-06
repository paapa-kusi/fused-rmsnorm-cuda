# Showcase UX audit

Audited the CUDA RMSNorm showcase on December 6, 2026, using Chrome 158.0.8127.108, Playwright 1.58.2, axe-core 4.11.1 and Lighthouse 13.0.1 on macOS. The baseline was local revision `e790c35`. Both runs opened local files in isolated headless browser contexts using the installed Chrome executable and browser pipes.

## Coverage

Every screenshot state was captured at **390 × 844**, **768 × 1024** and **1440 × 900** CSS pixels, each at **DPR 2**, under both light and dark OS preferences. The exhibit uses its supported dark palette under either preference. PNG sizes are respectively 780 × 1688, 1536 × 2048 and 2880 × 1800 pixels. Screenshots are viewport captures, scrolled to the relevant disclosure or table where applicable.

| View | Screenshot states | States |
| --- | --- | ---: |
| Simulation | Overview, estimated traffic, simulated latency, open reproduction, JavaScript disabled | 5 |
| Earlier measured RTX 2070 | Overview, latency captures 1 through 3, estimated traffic, open reproduction, JavaScript disabled | 7 |
| Supplied input fixture | Overview, estimated traffic, supplied latency, open reproduction, JavaScript disabled | 5 |
| Fusion crossover | Overview with disclosures closed, each of the four process disclosures open separately, résumé disclosure open | 6 |
| Dispatch holdout | Overview, CUDA Graph table, eager table | 3 |
| Warp intervention | Overview, CUDA Graph table, eager table | 3 |

The supplied-input fixture uses the checked-in first capture CSV and sidecar as test input to the documented import route. The rendered view labels that input as supplied. The build template itself is a generator input. All 12 shapes in each explorer were exercised programmatically across both metrics and applicable captures, for 120 checked combinations per run. The screenshots represent the layouts and controls at the default shape. The fixed evidence pages have no fetch, loading, selector, or abstention UI. Their displayed gate outcomes are static findings. The three explorers initialize from embedded data, with the JavaScript-disabled fallback captured separately.

## Findings

- At 1440 × 900, the main headline went from four lines (489 CSS px high) to two (183 px). It retained two lines at the tested phone and tablet sizes.
- Standalone navigation and raw-evidence links measured 17–20 CSS px high in the baseline. The adjusted links measure 44 px high and at least 44 px wide. Touch emulation activated the measured-view link, the crossover link, and disclosure summaries. Inline links embedded in evidence prose still follow line height.
- All three case studies now keep table captions readable within the visible width and cue horizontal scrolling where columns extend past the viewport. Open crossover tables gained explicit keyboard stops and accessible names. Arrow keys moved the overflow tables, and a touch drag scrolled the mobile crossover table by 138 CSS px in both runs.
- The keyboard skip link now transfers focus to the benchmark main landmark. The explicit outline remained visible. Both runs showed zero document-wide horizontal overflow in the scanned states. Horizontally constrained tables scroll within their own regions.
- With JavaScript disabled, the explorer now displays unavailability and the CLI command. The empty controls, placeholder values and indefinite loading copy were removed from that state.
- The select border contrast increased from 2.93:1 to 3.85:1 against its surrounding panel and from 2.56:1 to 3.36:1 against its fill. Manual WCAG luminance checks gave 7.70:1 for muted body text on the lightest gradient color, 9.57:1 for accent links and 10.40:1 for the warm focus outline on that same background. Warp navigation links measured 11.28:1 on their background.
- The checked-in pages were regenerated from their sources. Both embedded benchmark JSON payloads and all nine static table blocks are byte-for-byte identical to baseline.

## Test evidence and limits

The targeted Python suite passed all 14 showcase tests, including exact render comparisons and capture validation. The Node interaction suite passed for simulated, measured and supplied input. Axe ran on 156 JavaScript-enabled states in each stage. Its baseline reported the nested complementary landmark in 84 records and a non-focusable scrollable region in eight. The after run had zero axe violations. Axe marked color contrast for manual review in 150 of 156 records in each pass. The palette checks above cover the principal text, focus and form control colors.

Lighthouse navigation rejected the local file URLs with `INVALID_URL`. Its current-page accessibility snapshot ran in Chrome over Puppeteer's pipe and scored 100/100 on each of the five checked-in pages before and after. Performance, navigation and SEO scores are unavailable for this file-only audit. Native mobile browsers and assistive technology were outside the run.

## Artifacts and reproduction

The full local capture is **348 PNGs** totaling 118,761,994 bytes (113.3 MiB). This snapshot includes the screenshot manifest, raw check results, and two matched examples per stage. The historical source baseline and full PNG set are retained in the separate local archive.

| Evidence | Before | After |
| --- | --- | --- |
| Crossover table at 390 × 844 | [Screenshot](before/fusion-crossover--process-table-1--390x844--dark.png) | [Screenshot](after/fusion-crossover--process-table-1--390x844--dark.png) |
| JavaScript-disabled explorer at 390 × 844 | [Screenshot](before/index--scripts-disabled--390x844--dark.png) | [Screenshot](after/index--scripts-disabled--390x844--dark.png) |
| Playwright geometry, keyboard and axe results | [JSON](before/checks.json) | [JSON](after/checks.json) |
| Lighthouse snapshot results | [JSON](before/lighthouse.json) | [JSON](after/lighthouse.json) |

See the [screenshot checksums](screenshots.sha256) and [measured interaction details](interaction.json). Run from the repository root with an installed macOS Chrome and Node.

```sh
audit_tools=$(mktemp -d /tmp/cuda-rmsnorm-ux-tools.XXXXXX)
PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD=1 npm install --prefix "$audit_tools" \
  --no-save --ignore-scripts --no-audit --no-fund \
  playwright@1.58.2 axe-core@4.11.1 lighthouse@13.0.1 puppeteer-core@24.39.0
export NODE_PATH="$audit_tools/node_modules"


node docs/ux-audit/audit.cjs after
node docs/ux-audit/lighthouse.cjs after
python3 -B -m unittest discover -s tests -p '*showcase.py' -v
node tests/showcase_interaction.cjs
```

The capture commands write to `docs/ux-audit/after/` in the current checkout. The full screenshot checksum manifest describes the local archive. The next browser check is to open the two tracked mobile examples in Safari and exercise the horizontal table with VoiceOver.
