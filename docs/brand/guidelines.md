# RMSNorm Explorer brand guidelines: "Roofline"

A dark measuring instrument for one kernel comparison. The screen should feel like an instrument panel: warm graphite, drafting-grid precision, and light only where there is data. Brand page: [`showcase/brand/index.html`](../../showcase/brand/index.html), published at `/brand/index.html` once staged.

## Token contract for the UI builder

Link `brand.css` before the page stylesheet. From `showcase/explorer.html` that is `<link rel="stylesheet" href="brand.css">`. Section 1 of the file holds the `:root` tokens and `@font-face` rules. Section 2 applies only under `body.rn-brand` and does not affect other pages. Font URLs are relative to `brand.css`, so `brand-assets/` must be staged next to it.

| Token | Value | Use |
|---|---|---|
| `--rn-void` | `#0e0d0b` | Page edge, hero field base |
| `--rn-ground` | `#151412` | Page background |
| `--rn-surface` | `#1c1b18` | Panels, form controls |
| `--rn-raised` | `#25231f` | Foreground detail card, hover fill |
| `--rn-grid` | `#24221e` | Drafting grid only, decorative |
| `--rn-line` | `#3a3731` | Dividers and table rules, decorative |
| `--rn-edge` | `#7a7469` | Control borders: at least 3.38:1 on every surface |
| `--rn-text` | `#efebe3` | Body and headings: 13.2–16.3:1 |
| `--rn-muted` | `#aaa498` | Secondary text: at least 6.33:1 |
| `--rn-faint` | `#948e82` | Metadata, axis labels: at least 4.82:1 |
| `--rn-green` | `#5ef0a4` | **Candidate kernel** (packed/fused), measured state |
| `--rn-cyan` | `#5ad3ee` | **Framework baseline** (PyTorch, vLLM, Liger) |
| `--rn-violet` | `#b9a2ff` | **Estimate, simulation, model output** |
| `--rn-amber` | `#f0b35e` | Unmeasured or caution, always with text |
| `--rn-red` | `#ff8a7a` | Failure or parity miss, always with text |
| `--rn-on-accent` | `#0e0d0b` | Text on a filled accent: 13.4:1 on green |
| `--rn-*-wash` | 10% alpha green, cyan, violet | Row or band highlight behind data |
| `--rn-spectrum` | green to cyan to violet | One hairline or rule per view, never text |
| `--rn-focus-ring` | 2px ground gap + 2px `#efebe3` | `box-shadow` on `:focus-visible` |
| `--rn-selection` | green at 28% | `::selection` |
| `--rn-font-display` | Instrument Sans, variable wght 400–700, wdth 75–100 | All UI text and headings |
| `--rn-font-mono` | JetBrains Mono, variable wght 100–800 | Numbers, units, file paths, code |
| `--rn-step--1` … `--rn-step-4` | 13, 16, 18, 24, 32 px, display clamp 40–72 px | Type scale |
| `--rn-space-1` … `--rn-space-8` | 4, 8, 12, 16, 24, 32, 48, 72 px | Spacing |
| `--rn-gutter` | clamp(16px, 4vw, 48px) | Side gutter, 16px at 390px width |
| `--rn-target` | 44px | Minimum interactive height |
| `--rn-radius-s` / `-m` | 3px / 6px | Small radii suit a precision instrument |
| `--rn-shadow-card` | Offset soft shadow | Only the overlapping detail card |
| `--rn-ease-out`, `--rn-dur-fast/--rn-dur/--rn-dur-slow` | expo-out; 120/220/520ms | Durations become 0ms under `prefers-reduced-motion` |

All contrast ratios above are WCAG 2.x figures computed against `void`, `ground`, `surface` and `raised`. All text tokens pass AA on every surface, and every accent passes 4.5:1 as text.

Heading recipe: `font-family: var(--rn-font-display); font-weight: 600; font-stretch: 82–88%; letter-spacing: -.035em; line-height: 1.04`. Data recipe: `font-family: var(--rn-font-mono); font-variant-numeric: tabular-nums slashed-zero`.

## Identity

**The mark** is a roofline plot drawn by a warp. Four parallel lanes climb a memory-bandwidth slope and turn flat at a compute ceiling. The outer lane is lit green with a node at the knee, where a kernel stops being memory-bound. The inner lanes step down through cyan and violet to graphite and read as threads in lockstep. Drafting corner ticks frame the mark. The roofline knee is the question this project asks: how close does a fused RMSNorm get to the bandwidth roof? Files:

- `showcase/brand-assets/mark.svg`: full-colour mark on transparent, viewBox 48.
- `showcase/brand-assets/mark-mono.svg`: a three-lane simplification in `currentColor`, with inner lanes at 62% and 36% opacity, for sizes below 24px and for print.
- `showcase/brand-assets/favicon.svg`: the three spectral lanes on a void tile with 12px radius.
- `showcase/brand-assets/lockup.svg`: the mark plus the "RMSNorm Explorer" wordmark. Its text is live, so loading it through `<img>` falls back to the system sans. In HTML headers, inline the mark and set the name in HTML as `showcase/brand/index.html` does.

Construction: 48-unit grid, 3-unit stroke, round caps and joins. Lane *k* has its knee at (18+5k, 10+5k), climbs at a 2:1 slope from y=42, and runs flat to x=46.

Minimum size: 16px for the mono mark and 24px for the colour mark. Clear space equals one lane gap (1/8 of the mark) on every side.

**Colour logic.** Graphite carries the chrome. The spectral accent is reserved for data and the mark, following a Kubik-style constrained accent. A green, cyan or violet pixel means candidate, baseline or estimate. Never use them for decoration, nav, or buttons. The primary action is warm paper (`--rn-text`) on graphite.

**Type.** Instrument Sans, slightly condensed for headings and normal width for body. Its name fits the project; its compact grotesk shapes fit dense labels. JetBrains Mono is used only for measurements, units, shapes like `4096×8192`, and paths. Mono is not a costume.

**Composition patterns** borrow patterns only:

1. Drafting grid with annotations, after Kubik: a 32px grid masked at the edges, with dimension-line callouts in mono at `--rn-faint`.
2. Foreground detail card, after Crema: a `--rn-raised` card with `--rn-shadow-card` overlapping the hero drawing or chart. It holds the selected comparison's key numbers. On phones it stacks under the drawing with a slight negative overlap.
3. First action in the hero, after FlowCraft: the primary control or comparison CTA sits inside the hero above a luminous radial field built from green, violet and cyan at 8–13% alpha over void.

**Motion.** Use one authored moment: the roofline lanes draw once on load, staggered by 70ms with expo-out over 520ms. State changes may cross-fade numbers at `--rn-dur`. Nothing loops. `prefers-reduced-motion` removes the draw and zeroes durations.

## Measurement states, always shown as text

| State | Colour | Marker | Label |
|---|---|---|---|
| Measured | green | filled dot | "Measured · T4 receipt" |
| Estimated / simulated | violet | hollow dot, dashed series | "Estimated" / "Simulated fixture" |
| Unmeasured | amber | diamond | "Not measured" |

Colour never stands alone: each state carries its word, and estimated series use dashes as well as colour.

## Do

- Put a number, a unit and its measurement state together.
- Use one spectral hairline per view, at most.
- Keep native controls, at least 44px high with `--rn-edge` borders and the warm focus ring.
- Theme the browser surfaces: selection, scrollbar, caret and tabular numerals.
- Hold the 390px layout with no horizontal scroll. Long shape strings wrap with `overflow-wrap: anywhere`.

## Don't

- No gradient text, glow halos, glass, or neon on chrome.
- Don't use green for a "success" button or cyan for links; accents mean data.
- Don't repeat the hero-metric template: one big number with three small stats.
- No eyebrows or kickers above headings, and no 01/02/03 section numbers.
- Don't redraw the mark: no rotating it, adding lanes, filling the area under it, or recolouring the knee.
- Don't use emoji or Unicode glyphs as icons. Icons are authored SVG at a 1.5px stroke.

## Fonts and licences

| Family | Source pin | Subset | Size | Licence |
|---|---|---|---|---|
| Instrument Sans (variable wdth 75–100, wght 400–700) | `google/fonts@1179807583d55291a13604e30b6affd988d08bb4` `ofl/instrumentsans/InstrumentSans[wdth,wght].ttf` sha256 `b24f1812…389b33b1` | Basic Latin, Latin-1, typographic punctuation, arrows, `× − ≈ ≤ ≥ ≠ µ`; kern, liga, calt, tnum, lnum, case, ss01, ss02 | 67,184 B WOFF2 | SIL OFL 1.1, `showcase/brand-assets/fonts/OFL-InstrumentSans.txt` |
| JetBrains Mono (variable wght 100–800) | same pin, `ofl/jetbrainsmono/JetBrainsMono[wght].ttf` sha256 `48715a42…2ffeda` | same ranges; kern, zero, tnum | 19,584 B WOFF2 | SIL OFL 1.1, `showcase/brand-assets/fonts/OFL-JetBrainsMono.txt` |

Neither licence declares a Reserved Font Name, so the subset files keep the original family names. Subsetting used local `pyftsubset` from fontTools 4.55.3 with `--flavor=woff2`.
