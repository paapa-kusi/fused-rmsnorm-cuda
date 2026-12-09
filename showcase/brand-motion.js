"use strict";

// Explorer motion layer. Decisions and sources: docs/brand/motion.md.
// Observes the result the explorer already rendered and briefly settles it
// after a pointer-initiated change. It never writes text, ARIA, focus or
// layout, never delays a render, and does nothing on first paint, after
// keyboard input, under a reduce preference, or when anything is missing.
(() => {
  const SETTLE = { duration: 200, easing: "cubic-bezier(0.23, 1, 0.32, 1)" };
  const REVEAL = { duration: 150, easing: "cubic-bezier(0.23, 1, 0.32, 1)" };
  const CELLS = "#torch-p50, #torch-p95, #packed-p50, #packed-p95";
  const root = document.documentElement;
  const ratio = document.getElementById("ratio");
  const measured = document.getElementById("measured");
  const recover = document.getElementById("recover");
  if (!ratio || !measured || typeof MutationObserver !== "function") return;

  let modality = null;
  const listen = (type, value) => addEventListener(type, () => {
    modality = value;
  }, { capture: true, passive: true });
  listen("pointerdown", "pointer");
  listen("keydown", "keyboard");

  function allowed() {
    try {
      return modality === "pointer"
        && document.visibilityState === "visible"
        && root.dataset.motion !== "off"
        && typeof Element.prototype.animate === "function"
        && matchMedia("(prefers-reduced-motion: no-preference)").matches;
    } catch {
      return false;
    }
  }

  function play(element, frames, timing) {
    for (const running of element.getAnimations()) {
      if (running.id === "brand-motion") running.cancel();
    }
    element.animate(frames, timing).id = "brand-motion";
  }

  const snapshot = () => ({
    text: ratio.textContent,
    result: !measured.hidden,
    recover: Boolean(recover && !recover.hidden),
  });
  let previous = snapshot();

  function settle() {
    const current = snapshot();
    const resultChanged = current.result && (current.text !== previous.text || !previous.result);
    const recoverShown = current.recover && !previous.recover;
    previous = current;
    if (!allowed()) return;
    try {
      if (resultChanged) {
        play(ratio, [{ opacity: 0.55, transform: "translateY(3px)" }, { opacity: 1, transform: "none" }], SETTLE);
        for (const cell of measured.querySelectorAll(CELLS)) {
          play(cell, [{ opacity: 0.55 }, { opacity: 1 }], SETTLE);
        }
      }
      if (recoverShown) play(recover, [{ opacity: 0 }, { opacity: 1 }], REVEAL);
    } catch {
      // Fail closed: the rendered values are already final.
    }
  }

  try {
    const observer = new MutationObserver(settle);
    const visibility = { attributes: true, attributeFilter: ["hidden"] };
    observer.observe(ratio, { childList: true, characterData: true, subtree: true });
    observer.observe(measured, visibility);
    if (recover) observer.observe(recover, visibility);
  } catch {
    // Fail closed: the explorer works unchanged without motion.
  }
})();
