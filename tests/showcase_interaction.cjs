"use strict";
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { createContext, runInContext } = require("node:vm");
const path = require("node:path");
const dir = path.join(__dirname, "..", "showcase");
const html = readFileSync(path.join(dir, "index.html"), "utf8");
const script = readFileSync(path.join(dir, "lab.js"), "utf8");
const fixture = JSON.parse(html.match(/id="benchmark-data" type="application\/json">([^<]+)<\/script>/)[1]);

function mount(input) {
  const nodes = new Map();
  function element() {
    return { value: "", textContent: "", style: {}, events: {}, options: [],
      replaceChildren(...options) { this.options = options; },
      addEventListener(event, listener) { this.events[event] = listener; }
    };
  }
  for (const [, id] of html.matchAll(/id="([^"]+)"/g)) nodes.set(id, element());
  nodes.get("benchmark-data").textContent = JSON.stringify(input);
  nodes.get("metric").value = "logicalBytes";
  runInContext(script, createContext({ document: { getElementById: (id) => nodes.get(id), createElement: element } }));
  const change = (id, value) => {
    const node = nodes.get(id);
    node.value = value;
    node.events.change();
  };
  return { nodes, change };
}
const {nodes, change} = mount(fixture);
assert.match(nodes.get("evidence-title").textContent, /no GPU run/);
assert.equal(nodes.get("fused-value").textContent, "393,216 B");
assert.equal(nodes.get("unfused-value").textContent, "458,752 B");
change("rows", "256");
change("width", "4097");
assert.match(nodes.get("summary").textContent, /256 rows × 4097 width/);
assert.equal(nodes.get("fused-value").textContent, "25,171,968 B");
change("metric", "median");
assert.match(nodes.get("chart-label").textContent, /Simulated median/);
assert.equal(nodes.get("fused-value").textContent, "1.45 µs");
assert.match(nodes.get("summary").textContent, /No GPU speedup/);

const supplied = { ...fixture, source: "supplied_cuda_event_csv", metadata: {
  device: "Illustrative GPU", toolkit: "12.4.0", sm: "75", parity: "passed"
} };
const realView = mount(supplied);
assert.match(realView.nodes.get("evidence-title").textContent, /not independently verified/);
assert.match(realView.nodes.get("device").textContent, /Reported device: Illustrative GPU/);
realView.change("metric", "median");
assert.match(realView.nodes.get("chart-label").textContent, /Supplied event median/);
const reportHtml = readFileSync(path.join(dir, "measured.html"), "utf8");
const measured = JSON.parse(reportHtml.match(/id="benchmark-data" type="application\/json">([^<]+)<\/script>/)[1]);
const hardware = mount(measured);
assert.match(hardware.nodes.get("evidence-title").textContent, /Measured CUDA events/);
assert.match(hardware.nodes.get("evidence-copy").textContent, /36\/36.*1\.165–2\.157×/);
assert.equal(hardware.nodes.get("capture-rows").options.length, 3);
assert.match(hardware.nodes.get("summary").textContent, /Capture 1: 2\.080×/);
hardware.change("capture", "2");
assert.match(hardware.nodes.get("summary").textContent, /Capture 2: 2\.157×/);
hardware.change("rows", "256");
hardware.change("width", "4097");
assert.match(hardware.nodes.get("summary").textContent, /Capture 2: 1\.166×/);
hardware.change("metric", "logicalBytes");
assert.match(hardware.nodes.get("chart-label").textContent, /Estimated logical traffic/);
assert.equal(hardware.nodes.get("fused-value").textContent, "25,171,968 B");
assert.match(html, /href="measured.html"/);
console.log("Showcase interaction assertions passed (simulated, supplied, and measured views).");
