"use strict";
const byId = (id) => document.getElementById(id);
const options = (select, values) => {
  select.replaceChildren(...values.map((value) => {
    const option = document.createElement("option");
    option.value = option.textContent = value;
    return option;
  }));
};
const integer = new Intl.NumberFormat("en-US");
const latency = new Intl.NumberFormat("en-US", { maximumSignificantDigits: 4 });
const source = JSON.parse(byId("benchmark-data").textContent);
const simulated = source.source === "simulated";
const measured = source.source === "measured_local_rtx2070";
const factor = new Intl.NumberFormat("en-US", { minimumFractionDigits: 3, maximumFractionDigits: 3 });
const pairs = Object.keys(source.shapes).map((key) => key.split("x"));
const rows = byId("rows"), width = byId("width"), metric = byId("metric"), capture = byId("capture");

options(rows, [...new Set(pairs.map((shape) => shape[0]))]);
rows.value = pairs.some((shape) => shape[0] === "16") ? "16" : pairs[0][0];

function widthsForRow(preferred) {
  const widths = pairs.filter((shape) => shape[0] === rows.value).map((shape) => shape[1]);
  options(width, widths);
  width.value = widths.includes(preferred) ? preferred : widths[0];
}
widthsForRow("1024");

const title = byId("evidence-title");
const copy = byId("evidence-copy");
if (simulated) {
  title.textContent = "Simulation only · no GPU run attached";
  copy.textContent = "Logical bytes are architectural estimates. The latency tab shows generated fixtures, not measured performance.";
} else if (measured) {
  const e = source.evidence;
  title.textContent = "Measured CUDA events · NVIDIA GeForce RTX 2070";
  copy.textContent = `${e.wins}/${e.comparisons} shape/capture comparisons favored fusion (${factor.format(e.minRatio)}–${factor.format(e.maxRatio)}×). Captured ${e.date} in ${e.captureCount} sequential processes on one GPU.`;
  byId("device").textContent = `${e.host}; driver ${e.driver}; CUDA ${source.metadata.toolkit}; parity: ${source.metadata.parity}.`;
  for (const id of ["capture-field", "capture-detail", "raw-evidence"]) byId(id).hidden = false;
  options(capture, ["1", "2", "3"]);
  capture.value = "1";
  metric.value = "median";
} else {
  title.textContent = "Supplied CUDA event report · provenance not independently verified";
  copy.textContent = "The CLI validated the report structure and required sidecar fields. Device and parity status are as reported by the supplied artifacts.";
  byId("device").textContent = `Reported device: ${source.metadata.device}; SM ${source.metadata.sm}; toolkit ${source.metadata.toolkit}; parity: ${source.metadata.parity}.`;
}

function update() {
  const shapeKey = `${rows.value}x${width.value}`;
  const shape = source.shapes[shapeKey];
  const runs = measured ? source.captures[shapeKey] : null;
  const selected = runs ? runs[Number(capture.value) - 1] : null;
  if (runs) {
    byId("capture-rows").replaceChildren(...runs.map((run, i) => {
      const row = document.createElement("tr");
      const cells = [String(i+1), latency.format(run.unfused), latency.format(run.fused), factor.format(run.ratio) + "×"];
      row.replaceChildren(...cells.map((content) => {
        const cell = document.createElement("td");
        cell.textContent = content;
        return cell;
      }));
      return row;
    }));
  }
  const timing = metric.value === "median";
  const displayed = (path) => timing && selected ? selected[path] : shape[path][metric.value];
  const max = Math.max(displayed("unfused"), displayed("fused"));
  for (const path of ["unfused", "fused"]) {
    const value = displayed(path);
    byId(path + "-bar").style.width = (100 * value / max).toFixed(3) + "%";
    byId(path + "-value").textContent = timing ? latency.format(value) + " µs" : integer.format(value) + " B";
  }
  byId("chart-label").textContent = timing ? (simulated ? "Simulated median per call" : measured ? "Measured CUDA event median per call" : "Supplied event median per call") : "Estimated logical traffic per call";
  const label = `${rows.value} rows × ${width.value} width`;
  const difference = shape.unfused.logicalBytes - shape.fused.logicalBytes;
  byId("summary").textContent = timing
    ? (selected ? `${label}. Capture ${capture.value}: ${factor.format(selected.ratio)}× unfused / fused; ${selected.batches} batches per path.` : `${label}. ${shape.fused.samples} batches per path. ${simulated ? "No GPU speedup can be inferred." : "Latency does not identify the cause of a difference."}`)
    : `${label}. Fusion removes ${integer.format(difference)} logical bytes per call and one kernel launch.`;
  byId("metric-note").textContent = timing
    ? (simulated ? "These values are deterministic parser fixtures. They are identical across paths and shapes by construction." : "Each latency is the median of paired GPU-event batch averages. Use identical hardware, build flags, and capture conditions for comparisons.")
    : "Based on six versus seven FP32 accesses per element. The chart is an algorithmic count, not a hardware-counter reading.";
}
rows.addEventListener("change", () => { widthsForRow(width.value); update(); });
width.addEventListener("change", update);
metric.addEventListener("change", update);
capture.addEventListener("change", update);
update();
byId("explorer-fields").hidden = false;
byId("explorer-results").hidden = false;
