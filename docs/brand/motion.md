# Explorer motion

The benchmark explorer is an Operate surface: an engineer reads measured numbers and switches comparisons. Motion confirms that a pointer-driven change landed and gives the overview's comparison buttons a compact hover affordance. Everything else is instant.

Assets: [showcase/brand-motion.css](../../showcase/brand-motion.css) and [showcase/brand-motion.js](../../showcase/brand-motion.js).

## Integration contract

- Link `brand-motion.css` after `explorer.css`, and add `<script defer src="brand-motion.js"></script>` anywhere in `<head>`. The order relative to `explorer.js` does not matter.
- Stage both files next to `explorer.html` in the Pages allowlist.
- The script reads these existing hooks and does nothing if `#ratio` or `#measured` is missing:
  - `#ratio`, whose text changes when a comparison is shown;
  - `#measured`, whose `hidden` attribute toggles between measured and unmeasured states;
  - `#recover`, which is optional and fades in when it is revealed;
  - `#torch-p50`, `#torch-p95`, `#packed-p50` and `#packed-p95`, the latency cells that settle with the ratio.
- The CSS targets `.shape-table button` and treats `[aria-pressed="true"]` as the selected, settled state.
- Set `<html data-motion="off">` to turn the script off. Override `--motion-lift-shadow` if the surface palette changes.
- The explorer keeps full ownership of text, ARIA, focus, `hidden` and the URL. The motion layer only reads them and runs Web Animations API opacity and transform effects on elements that already show their final values.

## Behaviour

| Trigger | Motion | Purpose |
| --- | --- | --- |
| First paint or reload | None | The result arrives already settled, so screenshots and LCP are unaffected |
| Pointer change of a filter, an overview button or Return to measured comparison | `#ratio` opacity 0.55→1 with a 3px rise. The four latency cells go from 0.55 to 1 opacity. 200 ms, `cubic-bezier(0.23, 1, 0.32, 1)` | State indication. A swap from 1.894× to 1.896× is otherwise easy to miss |
| A pointer change reveals Return to measured comparison | Opacity 0→1, 150 ms, same curve | Draws attention to the recovery action |
| Hover over an unselected overview button with a fine pointer | 1px lift and soft shadow, 150 ms | Shows that the cell is a control |
| Press on an unselected overview button with a fine pointer | `scale(0.97)` at 120 ms | Press feedback |
| Any keyboard-initiated change | None | Keyboard paths stay instant |
| `prefers-reduced-motion: reduce`, or an unanswerable query | None in CSS or JS | Gates fail closed |
| Document not visible, or `<html data-motion="off">` | None | Avoids a dimmed number waiting on a paused timeline |

Values are final before any motion starts. `explorer.js` writes the text synchronously. The MutationObserver callback runs in the following microtask and only starts compositor-friendly animations. It never sets a delay, `fill`, `will-change` or an infinite iteration. A new animation cancels the running one on the same element.

## Decisions

- **No count-up on the ratio.** Emil Kowalski's `remove-animations` skill deletes numbers that count up on page load, and motion on functional data unless it shows a real change in value. A visual count would either rewrite `#ratio` text, which delays the exact value, or need an overlay layer. The settle carries the same information without either cost.
- **No load choreography or perpetual animation.** Impeccable's `animate.md` says Operate surfaces must not make users wait through page-load choreography, and that a nonessential loop must stop. The explorer has neither.
- **Keyboard-initiated actions are excluded.** Emil's frequency gate treats keyboard-initiated actions as a disqualifier. The script records whether the latest `pointerdown` or `keydown` came first and animates only after a pointer.
- **Reduced motion turns everything off.** Both sources say reduced motion means fewer and gentler effects, and they keep opacity feedback. In this layer every effect is a confirmation of text that has already changed, and the parent brief asks for a fail-closed gate, so the reduce path is static.
- **Hover is limited to fine pointers.** Emil's touch-device hover guidance is followed because touch taps fire false hovers. Only the overview's comparison buttons lift. The selected comparison stays flat.
- **Easing and durations come from the source tables.** The settle uses Emil's strong ease-out, `cubic-bezier(0.23, 1, 0.32, 1)`. Durations fall in the 100–160 ms press band and the 150–300 ms routine-change band. No `ease-in` is used.
- **The profile bars and table values stay static.** Animating them would decorate functional data and change no meaning.

## Sources

The guidance was read at pinned commits without installing anything or running a skill script. The Impeccable `context` launcher was not run, and `docs/product/` stood in for project context.

- Emil Kowalski, `emilkowalski/skill` at `fba220cc17cf5699e925e6b7eac006c36eed0d00`:
  - `skills/emil-design-eng/SKILL.md` covers the animation decision framework, touch hover gating and `prefers-reduced-motion`;
  - `skills/animate/SKILL.md` covers the build sequence, frequency gate and hard rules;
  - `skills/review-animations/STANDARDS.md` covers easing, duration, interruptibility, performance and accessibility;
  - `skills/remove-animations/SKILL.md` covers functional data and count-up on load;
  - `skills/animation-performance/SKILL.md` covers the transform/opacity rule and why `transition: all` is avoided;
  - `skills/find-animation-opportunities/SKILL.md` covers the frequency tiers.
- Impeccable 4.3.1, `pbakaus/impeccable` at `cb56ed6c19a07329a9fa0cd4e657bee040156593`:
  - `.agent/skills/impeccable/SKILL.md` covers the Operate mode;
  - `.agent/skills/impeccable/reference/animate.md` covers visitor mode, timing, keeping the default state visible and accessibility;
  - `.agent/skills/impeccable/reference/craft-floor.md` covers shadows with offset and blur and an ease-out from a visible default;
  - `.agent/skills/impeccable/reference/craft.md` is a deprecated alias that routes to new-work and adds no guidance;
  - `.agent/skills/impeccable/reference/delight.md` was read but not applied, because delight belongs to rare moments.

## Verification

An offline Playwright script lives outside the repository. It loads a `file://` copy of `showcase/explorer.html` with both assets injected and uses Chrome with networking disabled, at 1440 × 900 and at 390 × 844 with touch. It checks the following:

- the exact ratio is present at first paint, and nothing animates on load;
- text is final in the same task as the change;
- one pointer change produces five animations, each 200 ms or shorter;
- the node count and live regions do not change;
- focus stays where the explorer sends it;
- keyboard activation produces no motion;
- the recovery action fades in;
- hover lifts a button only with a fine pointer, and the selected button stays flat;
- `data-motion="off"` turns the script off;
- reduce turns off both the CSS and the JS;
- axe reports no serious or critical violations, and the page throws no errors.

On the working tree as of `e33d087`, the final script passed 46/46 in five consecutive runs. An earlier version used a fixed 260 ms sleep. On a cold headless start, its animations were still at `currentTime` 0 after 2 s, while the rendered text was already final. Those runs could not be reproduced warm, and rAF fired with the page visible. The script now waits on each animation's `finished` promise, and the layer skips motion when `document.visibilityState` is not `visible`. With the assets linked by the UI builder, `npx --no-install playwright test` passed 14 tests and skipped 4. That suite runs with `reducedMotion: 'reduce'`. An earlier full run under concurrent load took 29 minutes and failed once at the phone axe step. That test passed alone in 1.7 s and passed again in the full rerun.
