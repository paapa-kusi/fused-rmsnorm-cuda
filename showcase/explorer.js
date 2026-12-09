"use strict";

const byId = (id) => document.getElementById(id);
const filters = byId("filters");
const form = filters.form;
const status = byId("status");
const measured = byId("measured");
const recover = byId("recover");
const retry = byId("retry");
const receipt = byId("receipt");
const overview = byId("overview");
const overviewButtons = new Map();
const decimal = new Intl.NumberFormat("en-US", {
  minimumFractionDigits: 3,
  maximumFractionDigits: 3,
});
let evidence;

const formatRatio = (ratio) => `${decimal.format(ratio)}×`;
const formatShape = (shape) => shape.replace("×", " × ");

function definitionList(list, entries) {
  list.replaceChildren();
  for (const [label, value] of entries) {
    const term = document.createElement("dt");
    const definition = document.createElement("dd");
    term.textContent = label;
    definition.textContent = value;
    list.append(term, definition);
  }
}

function missingReason(selection) {
  if (selection.device === "rtx2070") {
    return "The RTX 2070 archive has custom split and fused timings. A matched framework run is unavailable.";
  }
  if (selection.precision === "bf16") {
    return "Tesla T4 lacks native BF16 instructions.";
  }
  if (selection.precision === "bf16-storage") {
    return "The T4 capture used FP16 inputs only. BF16-storage has no paired run.";
  }
  const framework = byId("baseline").selectedOptions[0].text;
  if (evidence.optional[selection.baseline] === "not_requested") {
    return `${framework} was unrun in this capture.`;
  }
  return "No eligible pair was recorded for this selection.";
}

function showMessage(message, action) {
  status.textContent = message;
  byId("loading-link").hidden = true;
  measured.hidden = true;
  recover.hidden = action !== "recover";
  retry.hidden = action !== "reload";
}

function showComparison(row) {
  const shape = formatShape(row.shape);
  const mode = byId("mode").selectedOptions[0].text;
  status.textContent = `Measured · ${evidence.device} · FP16 · ${shape} · ${mode} · PyTorch`;
  byId("ratio").textContent = formatRatio(row.ratio);
  byId("ratio-description").textContent = "Median paired PyTorch / packed latency";
  const [torch, packed] = row.latency;
  for (const [id, value] of Object.entries({
    "torch-p50": torch[0], "torch-p95": torch[1],
    "packed-p50": packed[0], "packed-p95": packed[1],
  })) {
    byId(id).textContent = decimal.format(value);
  }
  const [baselineError, packedError] = row.toleranceFractions;
  byId("tolerance-fractions").textContent =
    `Largest fraction of allowed normalized error: PyTorch ${(baselineError * 100).toFixed(1)}%, packed ${(packedError * 100).toFixed(1)}%.`;
  const hasProfile = row.mode === "eager" && row.shape === "4096×8192" && evidence.nsight.length > 0;
  byId("nsight").hidden = !hasProfile;
  byId("nsight-missing").hidden = hasProfile;
  recover.hidden = true;
  retry.hidden = true;
  measured.hidden = false;
  for (const [comparison, button] of overviewButtons) {
    button.setAttribute("aria-pressed", String(comparison === row));
  }
}

function restoreMeasuredFilters() {
  byId("device").value = "t4";
  byId("precision").value = "fp16";
  byId("baseline").value = "torch_native";
}

function buildOverview() {
  const ranked = [...evidence.comparisons].sort((a, b) => a.ratio - b.ratio);
  const lowest = ranked[0];
  const highest = ranked.at(-1);
  const modes = Array.from(byId("mode").options);
  const lowestMode = modes.find((option) => option.value === lowest.mode).text;
  byId("overview-range").textContent = `Derived from ${ranked.length} measured T4 FP16 comparisons vs PyTorch · ${formatRatio(lowest.ratio)}–${formatRatio(highest.ratio)} · Lowest at ${formatShape(lowest.shape)}, ${lowestMode}`;

  for (const shape of byId("shape").options) {
    const tr = byId("shape-rows").insertRow();
    const label = document.createElement("th");
    label.scope = "row";
    label.textContent = shape.text;
    tr.append(label);
    for (const mode of modes) {
      const cell = tr.insertCell();
      const row = evidence.comparisons.find((item) => item.shape === shape.value && item.mode === mode.value);
      if (!row) {
        cell.textContent = "Unmeasured";
        continue;
      }
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = formatRatio(row.ratio);
      button.setAttribute("aria-label", `${shape.text}, ${mode.text}, ${button.textContent}`);
      button.addEventListener("click", () => {
        byId("shape").value = row.shape;
        byId("mode").value = row.mode;
        applySelection();
        status.focus();
      });
      overviewButtons.set(row, button);
      cell.append(button);
    }
  }
}

function render() {
  const selection = Object.fromEntries(new FormData(form));
  const canMatch = selection.device === "t4" && selection.precision === "fp16"
    && selection.baseline === "torch_native";
  const row = canMatch && evidence.comparisons.find(
    (item) => item.shape === selection.shape && item.mode === selection.mode
  );
  if (row) {
    showComparison(row);
  } else {
    receipt.open = false;
    overview.open = false;
    showMessage(`Not measured · ${missingReason(selection)}`, "recover");
  }
}

function readSelection() {
  const params = new URLSearchParams(location.search);
  for (const select of form.querySelectorAll("select")) {
    const value = params.get(select.name);
    if (Array.from(select.options).some((option) => option.value === value)) {
      select.value = value;
    }
  }
}

function applySelection() {
  render();
  const url = new URL(location.href);
  for (const [name, value] of new FormData(form)) {
    url.searchParams.set(name, value);
  }
  history.replaceState(null, "", url);
}

function initialize() {
  evidence = JSON.parse(byId("evidence").textContent);
  if (evidence.comparisons.length === 0) {
    showMessage("No comparisons are available in this evidence bundle. Open an earlier exhibit below or reload the comparison.", "reload");
    return;
  }
  definitionList(byId("conditions"), Object.entries(evidence.conditions));
  definitionList(byId("protocol"), Object.entries(evidence.protocol));
  const [atol, rtol] = evidence.tolerances;
  byId("normalized").textContent = `FP64 reference · atol ${atol} · rtol ${rtol}`;
  const profileNames = {
    candidate_vector: "Packed CUDA",
    custom_fused: "Original fused",
    candidate_shuffle: "Shuffle",
  };
  definitionList(byId("bandwidth"), evidence.nsight.map((row) => [
    profileNames[row.method],
    `${row.achieved_dram_gb_s.toFixed(2)} GB/s · ${row.nominal_peak_percent.toFixed(2)}% of nominal peak`,
  ]));
  buildOverview();
  readSelection();
  byId("loading-link").hidden = true;
  filters.disabled = false;
  render();
  form.addEventListener("change", applySelection);
  form.addEventListener("submit", (event) => event.preventDefault());
  recover.addEventListener("click", () => {
    restoreMeasuredFilters();
    byId("baseline").focus();
    applySelection();
  });
}

try {
  initialize();
} catch {
  filters.disabled = true;
  showMessage("The comparison evidence could not load. Reload the page or open an earlier exhibit below.", "reload");
}
