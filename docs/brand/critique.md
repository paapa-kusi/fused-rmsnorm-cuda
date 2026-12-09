# RMSNorm Explorer & Brand Critique (Iteration 2 Final)

> **Verdict: No P0 or P1 blockers.** Evaluated at pinned Iteration 2 app revision `d8e1d601448c0e8ec4c5dea9c41b40a43efd299e` (PR #20) against committed Iteration 1 baseline `e33d087` on `redesign/benchmark-explorer`. All P1 findings identified during iteration (phone `CUDA graph` select clipping, desktop DRAM dominance / empty panel, mobile `CLS = 0.438` layout-shift race, and `axe-core` `region` landmark violation) plus P2 craft-floor items (tracking floor, banned eyebrow, green glow halo, skip link, and brand 390 px lane annotation) are resolved and verified. Zero `axe-core` violations across all impact levels (`0 / 0 / 0`), `0 px` horizontal overflow, `0` controls `< 44 px` on the explorer, and **`CLS = 0.000`** across all 7 cold runs on desktop and phone.

## Provenance, Task IDs & Asset Fingerprints

- **Committed baseline (Iteration 1):** `e33d087` (extracted cleanly via `git archive e33d087 showcase evidence` into `<scratch>/iter1-snapshot`).
- **Pinned final implementation (Iteration 2):** `d8e1d601448c0e8ec4c5dea9c41b40a43efd299e` (PR #20; frozen into `<scratch>/iter2-final-stable` before measurement). `python3 -B showcase/build_explorer.py --check` exited `0`, and `explorer.html`, `explorer.css`, and `brand/index.html` matched the builder's staged Pages tree (`build/iter2-pages.FTHecA/site`) byte-for-byte.
- **Original Round 1 artifacts preserved untouched:** [`docs/product/artifacts/after-desktop.png`](../product/artifacts/after-desktop.png) (`3876647e…2f7747`) and [`docs/product/artifacts/after-phone.png`](../product/artifacts/after-phone.png) (`5cdb31d7…e9a6b3`).
- **Playwright snapshot verification (byte-identical):**
  - [`artifacts/after-desktop.png`](artifacts/after-desktop.png) (`1440×900`, SHA-256 `f4f1a1fa86733a811ebe0a67f8aed334a97704a932214464166573c2589dd67f`) === `tests/explorer/explorer.spec.cjs-snapshots/after-desktop-darwin.png`
  - [`artifacts/after-phone.png`](artifacts/after-phone.png) (`390×844`, SHA-256 `1a60ba39bcdca07d092e51f90e5f89015f1ce6cc7bcdc890be20c86a68142806`) === `tests/explorer/explorer.spec.cjs-snapshots/after-phone-darwin.png`
- **Brand guide final captures (`d8e1d601448c0e8ec4c5dea9c41b40a43efd299e`):**
  - [`artifacts/brand-desktop.png`](artifacts/brand-desktop.png) (`1440×900`, SHA-256 `c139d657355ee26a3ccb3fb94306457c262d9c9a29de06c77ad4a179e21bc5c7`)
  - [`artifacts/brand-phone.png`](artifacts/brand-phone.png) (`390×844`, SHA-256 `0dbca8bcc34596578abf54b614aef8a63aa14a0ef35094658eeb693f4481aa83`)

### Measured Source Fingerprints (`d8e1d601448c0e8ec4c5dea9c41b40a43efd299e`)

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `showcase/explorer.html` | 19,403 | `4f52262b1b974d9257a6803e9b007eb6fff37f1e5ebe4a9102822792e047305e` |
| `showcase/explorer.css` | 11,966 | `647daa383f547e1f0f191a60e04e97bcb88e543b28899104061a9727a046381d` |
| `showcase/explorer.js` | 9,061 | `a83e349c3d14901c2eabec12fa843f0cabab6623b1e5b01b816cad02b9613d67` |
| `showcase/brand.css` | 16,407 | `f5ac2b6befe3b44ca22b3d1ae0317034ecd0f5ff11153996733bee628eb8b853` |
| `showcase/brand-motion.css` | 1,203 | `d50c93d9223f0794143e4812b708a6dd4be20b32800dab77eb02723c2a8a4799` |
| `showcase/brand-motion.js` | 2,990 | `f6e5390cf0df3c0e9286b5ac580160937445dc321049de279ba4bc927ef9db3c` |
| `showcase/brand/index.html` | 18,909 | `a9ac473104d91caf60c5e9175ff5d7f70e29ede1d476f20250cdf41ef652aeb7` |
| `showcase/brand-assets/fonts/instrument-sans-var.subset.woff2` | 67,184 | `54b4829822e3861d596a6cab385a0444defd3d0ae049ee37536125258546a7e3` |
| `showcase/brand-assets/fonts/jetbrains-mono-var.subset.woff2` | 19,584 | `36b731c55b0827672748557e319b6c17fdc5247f8af33317e39b92ef724bfed2` |
| `showcase/brand-assets/mark.svg` | 675 | `42802b06a16ef78d3a213c970cd7a391b412ce7206afac6bdd819e5585274e7b` |
| `showcase/brand-assets/favicon.svg` | 502 | `ba12fd4352e23499ac88560e3f26c8e9c8061423359b610ee54cc0e4013d09a4` |

### T3 Swarm & Skill Receipts

| Role | Provider / Model | T3 Thread / Task ID |
| --- | --- | --- |
| Coordinator | codex / `gpt-6.2-sol` | `mcp:5305337c-95bc-4764-addb-038ba9bbda74` |
| Prior Critic (Iter 1 baseline) | antigravity / `gemini-4-neon` | `delegate-task:1aeed0ac-5ed0-4238-a0fc-05b80ed1edae` |
| Current Critic (Iter 2 final) | antigravity / `gemini-4-neon` | `delegate-task:816e64fe-77ef-41e2-a91e-99b64dff5a9b` |
| Brand designer | claudeAgent / `claude-opus-5-5` | `delegate-task:a1b0b958-22e3-4686-9f06-3bddb1496eb5` |
| Explorer builder | codex / `gpt-6.2-sol` | `delegate-task:75e6bcc2-2f4d-4faf-afb5-5f59d0da41e5` |
| Motion engineer | claudeAgent / `claude-sonnet-5-5` | `delegate-task:4b9424ab-8dd2-4d51-8b39-ad86cdf8bfd7` |
| Fresh-eyes reviewer | claudeAgent / `claude-sonnet-5-5` | `delegate-task:dcf8c2e3-0525-4cab-a748-e58e91bab4d9` |

Pinned rubric & skill receipts (read locally without running installers or skill scripts):
- **Impeccable 4.3.1** (`cb56ed6c19a07329a9fa0cd4e657bee040156593`): `SKILL.md`, `reference/operate.md`, `reference/craft-floor.md`, `reference/critique.md`.
- **Taste 2.5.1** (`952435f63acece7d2fcb4b4d3c1786c1c43603e0`): `README.md`, `SKILL.md`, `perf.md`.
- Companion receipts verified for consistency: UI UX Pro Max (`7f69fed6a2717900085f1bc3b263721f8ba025e2`), Emil Kowalski (`fba220cc17cf5699e925e6b7eac006c36eed0d00`), Superpowers (`0722921d5542fc593105c27bd52630babd8b8c2a`).
- Benchmark evidence receipts unchanged from committed `evidence/tesla-t4-colab-2026-12-06/` (`timings.csv`, `summary.csv`, `parity.jsonl`, `receipt.json`, `ncu/summary.json`, and 3 eager Nsight exports).

---

## Offline Performance & Weight Comparison (`file://`, Zero Ports)

### Method & Host-Load Disclosure
- **Browser & protocol:** Installed macOS Google Chrome `158.0.8127.108` via Playwright `1.58.2`, Node `v23.6.1`, strictly `file://`, `offline: true`, `reducedMotion: 'reduce'`, `deviceScaleFactor: 1`, `n = 7` independent cold `browser.newContext()` runs per viewport. Zero servers or open ports.
- **Exact repeat command:**
  ```bash
  NODE_PATH=<repo>/node_modules \
  node <scratch>/measure_explorer.cjs \
    <scratch>/iter2-final-stable/showcase/explorer.html \
    <scratch>/final-stable-metrics \
    --samples 7
  ```
- **Loaded page weight method:** Exact sum of Playwright `response.body()` lengths for every loaded resource, cross-checked against CDP `Network.loadingFinished` (`encodedDataLength`) and `fs.statSync`. (`performance.getEntriesByType('resource')` returns `0` entries under `file://` in Chromium 158; `PerformanceNavigationTiming` covers only the HTML document: `navDecodedBodySize = 19,403 B`, `navTransferSize = 19,703 B`.)
- **Baseline spread / host-load disclosure:** The standalone Iteration 1 baseline (`baseline-iter1/metrics.json`) hit a desktop LCP outlier of `2,336 ms` on sample 1 (`min 168 .. max 2,336 ms`, median `280 ms`) during concurrent swarm CPU load. Comparing that unpaired baseline directly against the quiet-host final run (`152 ms`) would falsely claim a speedup. To control host load before interpreting speed, we executed a **paired alternating A/B/B/A rerun (`n = 7` pairs per viewport)** in one session comparing clean `e33d087` vs frozen `d8e1d601448c0e8ec4c5dea9c41b40a43efd299e`. All timings are CPU-rendered local `file://` measurements valid for same-host relative comparison only (not field CrUX LCP).

### Loaded Page Weight (Exact Response Bodies, Invariant Across All 7 Cold Runs)

| Surface | Resources | Total Bytes | Breakdown |
| --- | ---: | ---: | --- |
| **Explorer — Iter 1 Baseline (`e33d087`)** | 3 | **29,095 B** (28.4 KiB) | `explorer.html` 16,950 B · `explorer.css` 4,914 B · `explorer.js` 7,231 B |
| **Explorer — Iter 2 Final (`d8e1d601`)** | 10 | **148,975 B** (145.5 KiB) | `explorer.html` 19,403 B · `brand.css` 16,407 B · `explorer.css` 11,966 B · `brand-motion.css` 1,203 B · `explorer.js` 9,061 B · `brand-motion.js` 2,990 B · `instrument-sans-var.subset.woff2` 67,184 B · `jetbrains-mono-var.subset.woff2` 19,584 B · `mark.svg` 675 B · `favicon.svg` 502 B |
| **Delta (Iter 2 vs Iter 1)** | +7 | **+119,880 B** (`5.12×`) | Self-hosted WOFF2 fonts = 86,768 B (72.4% of delta; well below Taste's 160 KiB WARN font budget); CSS = +24,662 B (includes ~10 KiB of brand-page-only rules in `brand.css`) |
| **Brand Guide (`showcase/brand/index.html`)** | 8 | **124,660 B** (121.7 KiB) | `index.html` 18,909 B · `brand.css` 16,407 B · 2 fonts 86,768 B · `mark.svg` 675 B · `lockup.svg` 897 B · `favicon.svg` 502 B (loaded as image + icon) |

### Directly Observed LCP & CLS (`n = 7` Cold Contexts per Viewport)

| Run / Viewport | Baseline (`e33d087`) LCP median (min..max) | Final (`d8e1d601`) LCP median (min..max) | Paired Delta (Final − Base) | Baseline CLS median (min..max) | Final CLS median (min..max) |
| --- | --- | --- | --- | --- | --- |
| **Standalone (`measure_explorer.cjs`)** — Desktop `1440×900` | 280 ms (168..2,336)* (`p.subtle`) | **152 ms** (152..184) (`h1`) | *Unpaired — see paired row* | 0.082 (0.000..0.082) | **0.000** (0.000..0.000) |
| **Standalone (`measure_explorer.cjs`)** — Phone `390×844` | 204 ms (132..388) (`p.subtle`) | **144 ms** (144..152) (`h1`) | *Unpaired — see paired row* | **0.264** (0.264..0.264) | **0.000** (0.000..0.000) |
| **Paired alternating A/B** — Desktop `1440×900` | **184 ms** (136..216) (`p.subtle`) | **252 ms** (172..268) (`h1`) | **+48 ms** (+4..+104; 7/7 slower) | 0.000 (0.000..0.082; 2/7 non-zero) | **0.000** (0.000..0.000) |
| **Paired alternating A/B** — Phone `390×844` | **136 ms** (112..156) (`p.subtle`) | **192 ms** (160..328) (`h1`) | **+56 ms** (+16..+192; 7/7 slower) | 0.000 (0.000..**0.264**; 2/7 at 0.264) | **0.000** (0.000..0.001) |

\* Unpaired baseline desktop sample 1 spiked to `2,336 ms` under concurrent host load.

**Speed, weight & stability verdict:**
- **CLS eliminated:** Adding `blocking="render"` on the small (`9,061 B`) local `<script defer blocking="render" src="explorer.js">` eliminated the first-paint layout-shift race that caused `0.264` mobile CLS in Iteration 1 and `0.438` in the pre-fix Iteration 2 candidate. Final `CLS` is **`0.000`** across all 7 standalone desktop runs, all 7 standalone phone runs, and all 7 paired desktop runs (max `0.001` on 1 of 7 paired phone runs — well inside Taste's `< 0.1` PASS threshold).
- **LCP trade-off disclosed honestly:** In paired alternating A/B sampling, rendering 2 self-hosted WOFF2 fonts + render-blocking the local `9 KiB` `explorer.js` adds **+48 ms** desktop median and **+56 ms** phone median (`252 ms` desktop / `192 ms` phone in paired A/B; `152 ms` desktop / `144 ms` phone standalone), remaining an order of magnitude below Taste's `4,500 ms` WARN budget.
- **Weight:** `145.5 KiB` total (`84.7 KiB` fonts, `28.9 KiB` CSS, `11.8 KiB` JS) passes every Taste `perf.md` check cleanly.

---

## Verified Improvements Over Iteration 1

1. **Cohesive dark instrument identity & contrast:** Warm graphite "Roofline" palette with self-hosted `Instrument Sans` and `JetBrains Mono` (`tabular-nums`, `slashed-zero`), themed scrollbars, selection highlight, and WCAG AA contrast (`>= 6.33:1` on all inspected text; `#ratio` `10.81:1`, `#torch-p50` `8.95:1`, `#status` `6.95:1`, control borders `3.38:1`).
2. **CLS elimination (`0.264` → `0.000` on phone, `0.082` → `0.000` on desktop):** `blocking="render"` on `explorer.js` ensures the measured state paints on frame 1 without shifting `.limits` or flashing the loading link, and shifts the LCP element cleanly from `p.subtle` to `h1` on both viewports.
3. **Accessibility parity restored (`axe-core 4.11.1` = `0 / 0 / 0`):** `<header class="masthead">` banner landmark and `<a class="skip" href="#device">Skip to comparison</a>` restored zero violations across all impact levels in default, expanded, and unmeasured states at `1440×900` and `390×844`.
4. **Controls, scope & separate Nsight hierarchy:**
   - Phone `#mode` expanded to `174 px` (50/50 row with `#baseline`), displaying `"CUDA graph"` (`85 px`) with zero clipping.
   - Separate Nsight Compute DRAM readout scaled down to `43.2 px` (`540` weight), clearly subordinate to `#ratio` (`74.9 px` bold). On the 19 non-`4096×8192 eager` selections, `#profile-empty` collapses into a compact neutral note (`No matching DRAM profile`).
   - `.subtle` states end-to-end CUDA event intervals and eager host submission gaps; parity details state `"Largest share of the allowed normalized error for this pair"`; `.shape-table` buttons underline interactive ratios and keep `44 px` height plus amber + `"Lowest"` text at `128 × 8192` CUDA graph.
5. **Craft-floor alignment:** Removed banned `<p class="eyebrow">Paired timing</p>`, removed zero-offset green glow halo on `.profile-packed .profile-track span`, and relaxed `h1`, `.ratio`, and `#profile-peak` tracking to `-0.035em` (inside Impeccable's `-0.04em` floor).
6. **Restrained fail-closed motion:** Verified `0` animations on load, `0` under `prefers-reduced-motion: reduce`, `0` `brand-motion` animations on keyboard `Enter`, and `5` brief `200 ms` `brand-motion` settle animations only after pointer-initiated state changes under `no-preference`.
7. **Brand guide (`showcase/brand/index.html`):** Verified labeled styling specimens (`Styling specimen · no benchmark values`, `GB/s · µs · × · % · 0123456789`) with zero hand-repeated benchmark figures, cleared `"lane gap"` SVG annotation (`y="107"`) at both `1440×900` and `390×844`, `0` `axe-core` violations, `0 px` overflow, and static `.rn-draw` lanes under `prefers-reduced-motion: reduce`.

---

## Remaining Minor Observations (P2–P3, Non-Blocking)

- **[P2 · Explorer · Payload Hygiene]** `explorer.html` loads all `16,407 B` of `brand.css`, including ~10 KiB of Section 2 (`body.rn-brand`) rules used only on `showcase/brand/index.html`. Splitting shared tokens + `@font-face` into a smaller token sheet would trim ~10 KiB from `explorer.html` with no visual change.
- **[P2 · Explorer · Fold Peek]** On `390×844`, the top border and heading of `Output parity · PASS` peek across the `844 px` bottom fold; on `1440×900`, the top borders of `.comparison-facts` peek at `y=892..900`. Both are cleaner than the earlier half-sliced `.subtle` text line, and all primary controls, ratio, latencies, and both disclosures sit completely above the fold.
- **[P3 · Explorer · Controls]** Three of five filter dropdowns (`Device`, `Precision`, `Baseline`) remain mostly unmeasured; `Unmeasured comparison` optgroups and above-the-fold `Compare shapes` mitigate dead-end friction.
- **[P3 · Brand Guide · Notes]**
  - At `1440×900`, top borders of the `Surfaces and lines` swatch cards peek at `y=900`.
  - **Taste §6 violet exception:** `--rn-violet` (`#b9a2ff`) is an intentional, documented semantic token reserved strictly for *Estimated / Simulated* data (never chrome, and unused on the measured explorer), following Impeccable's committed-brief precedence rule.
  - Footer inline prose links (`OFL-InstrumentSans.txt`, `OFL-JetBrainsMono.txt`, `benchmark explorer`) are `18 px` tall (exempt as running-text links under Taste `tap-size`; all top-nav links and buttons are `>= 44 px`).

---

## Captures Index

| View | Before (Iter 1 · `e33d087`) | After (Iter 2 · `d8e1d601`) |
| --- | --- | --- |
| Explorer Desktop `1440×900` | [`docs/product/artifacts/after-desktop.png`](../product/artifacts/after-desktop.png) | [`artifacts/after-desktop.png`](artifacts/after-desktop.png) |
| Explorer Phone `390×844` | [`docs/product/artifacts/after-phone.png`](../product/artifacts/after-phone.png) | [`artifacts/after-phone.png`](artifacts/after-phone.png) |
| Brand Guide Desktop `1440×900` | — | [`artifacts/brand-desktop.png`](artifacts/brand-desktop.png) |
| Brand Guide Phone `390×844` | — | [`artifacts/brand-phone.png`](artifacts/brand-phone.png) |
