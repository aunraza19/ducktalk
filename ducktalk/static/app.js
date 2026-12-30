"use strict";
// DuckTalk frontend: plain JavaScript, no libraries. Everything that comes from a CSV or from the model is inserted
// with textContent (never innerHTML), so a hostile CSV or model reply cannot inject markup or script.

const $ = (sel) => document.querySelector(sel);
const SHOW_ROWS = 200;
const state = { tables: [], isDemo: false, running: false, controller: null, warming: false, modelOk: false,
                columns: [], rows: [], sqlRaw: "", lastQuestion: "", chart: null, inputMsg: "" };

// ---------------------------------------------------------------- helpers
async function api(path, opts) {
  const res = await fetch(path, opts);
  let body = null;
  try { body = await res.json(); } catch (_) { /* not JSON */ }
  if (!res.ok) {
    const d = body && body.detail;
    throw new Error(typeof d === "string" ? d : `Request failed (${res.status})`);
  }
  return body;
}

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") node.className = v; else node.setAttribute(k, v);
  }
  for (const c of children) node.append(c);
  return node;
}

function notice(msg) {
  const n = $("#notice");
  n.textContent = msg || "";
  n.hidden = !msg;
  clearTimeout(notice.t);
  if (msg) notice.t = setTimeout(() => (n.hidden = true), 9000);
}

function setStatus(text, kind = "") {
  const s = $("#status");
  s.textContent = text;
  s.className = "status " + kind;
}

function fillTable(table, columns, rows) {
  const numeric = columns.map((_, i) => rows.some((r) => r[i] !== null) && rows.every((r) => r[i] === null || typeof r[i] === "number"));
  const head = el("tr");
  columns.forEach((c, i) => head.append(el("th", numeric[i] ? { class: "num" } : {}, c)));
  const body = document.createDocumentFragment();
  rows.forEach((r) => {
    const tr = el("tr");
    r.forEach((v, i) => {
      if (v === null) tr.append(el("td", numeric[i] ? { class: "null num" } : { class: "null" }, "—"));
      else tr.append(el("td", typeof v === "number" ? { class: "num" } : {},
                        typeof v === "number" ? v.toLocaleString(undefined, { maximumFractionDigits: 4 }) : String(v)));
    });
    body.append(tr);
  });
  table.replaceChildren(el("thead", {}, head), el("tbody", {}, body));
}

// ---------------------------------------------------------------- chart (plain CSS bars, only when the result suits one)
const CHART_MAX_ROWS = 25;
const isNum = (v) => typeof v === "number" && Number.isFinite(v);

// A label column (first) plus the first all-numeric, non-negative column after it; 2..25 rows.
function chartShape(columns, rows) {
  if (columns.length < 2 || rows.length < 2 || rows.length > CHART_MAX_ROWS) return null;
  for (let c = 1; c < columns.length; c++) {
    if (rows.every((r) => isNum(r[c]) && r[c] >= 0) && rows.some((r) => r[c] > 0)) return { label: 0, value: c };
  }
  return null;
}

function drawChart(columns, rows, shape) {
  const max = Math.max(...rows.map((r) => r[shape.value]));
  const fmt = (v) => v.toLocaleString(undefined, { maximumFractionDigits: 2 });
  const box = $("#chart");
  box.setAttribute("aria-label", `Bar chart of ${columns[shape.value]} by ${columns[shape.label]}`);
  box.replaceChildren(...rows.map((r) => {
    const name = r[shape.label] === null ? "—" : String(r[shape.label]);
    const fill = el("div", { class: "fill" });
    fill.style.width = `${(r[shape.value] / max) * 100}%`;
    return el("div", { class: "bar" }, el("span", { class: "name", title: name }, name),
              el("div", { class: "track" }, fill), el("span", { class: "val" }, fmt(r[shape.value])));
  }));
}

function showView(view) {
  const chart = view === "chart" && state.chart;
  $("#table-view").hidden = !!chart;
  $("#chart").hidden = !chart;
  $("#view-table").classList.toggle("on", !chart);
  $("#view-chart").classList.toggle("on", !!chart);
}

// ---------------------------------------------------------------- recent questions (kept by the server, per data set)
function renderHistory(list) {
  const ul = $("#history");
  ul.replaceChildren();
  list.forEach((q) => {
    const b = el("button", { type: "button", title: q }, q);
    b.addEventListener("click", () => { $("#question").value = q; $("#question").focus(); });
    ul.append(el("li", {}, b));
  });
  $("#history-box").hidden = !list.length;
}

// ---------------------------------------------------------------- model badge
async function refreshHealth() {
  const badge = $("#model-badge"), text = $("#model-text");
  try {
    const h = await api("/api/health");
    state.modelOk = h.model_ok;
    if (state.tables.length && !h.has_data) {                     // the app was restarted: its data and history are gone
      applyState(await api("/api/tables")); clearResult(); $("#question").value = "";
      notice("DuckTalk was restarted, so the loaded data was cleared. Load it again to continue.");
    }
    if (!h.model_ok) { badge.className = "badge bad"; text.textContent = "Model not running (start with run.bat)"; }
    else if (state.warming) { badge.className = "badge busy"; text.textContent = "Preparing the model for your data…"; }
    else { badge.className = "badge ok"; text.textContent = "Model ready · offline"; }
  } catch (_) {
    state.modelOk = false;
    badge.className = "badge bad"; text.textContent = "App not reachable";
  }
  updateControls();
}

function updateControls() {
  const hasData = state.tables.length > 0;
  $("#question").disabled = !hasData;
  $("#btn-ask").disabled = !hasData || state.running;
  $("#btn-ask").hidden = state.running;
  $("#btn-stop").hidden = !state.running;
  $("#btn-clear").hidden = !hasData;
  $("#no-tables").hidden = hasData;
  $("#chips").hidden = !(state.isDemo && hasData);
}

// ---------------------------------------------------------------- data panel
function applyState(s) {
  state.tables = s.tables;
  state.isDemo = s.is_demo;
  renderHistory(s.history || []);
  const total = s.tables.reduce((n, t) => n + t.rows, 0);
  $("#data-summary").textContent = s.tables.length
    ? `${s.tables.length} table${s.tables.length === 1 ? "" : "s"} · ${total.toLocaleString()} rows` : "";
  const list = $("#tables");
  list.replaceChildren();
  s.tables.forEach((t) => {
    const open = el("button", { type: "button", class: "name", title: "Preview this table" },
                    el("strong", {}, t.name), el("span", {}, `${t.rows.toLocaleString()} rows`));
    open.addEventListener("click", () => previewTable(t));
    const rm = el("button", { type: "button", class: "x", "aria-label": `Remove ${t.name}`, title: "Remove this table" }, "Remove");
    rm.addEventListener("click", () => removeTable(t.name));
    list.append(el("li", {}, open, rm));
  });
  if (document.activeElement !== $("#glossary") && (s.glossary !== undefined)) $("#glossary").value = s.glossary || "";
  updateControls();
}

async function afterDataChange() {
  clearResult();
  $("#question").value = "";
  if (!state.tables.length) return;
  state.warming = true; refreshHealth();
  try { await api("/api/warmup", { method: "POST" }); } catch (_) { /* optional */ }
  state.warming = false; refreshHealth();
}

async function loadDemo() {
  notice("");
  try { applyState(await api("/api/demo", { method: "POST" })); afterDataChange(); }
  catch (e) { notice(e.message); }
}

async function uploadFiles(fileList) {
  const files = [...fileList];
  if (!files.length) return;
  const form = new FormData();
  files.forEach((f) => form.append("files", f, f.name));
  notice("");
  try {
    const j = await api("/api/upload", { method: "POST", body: form });
    applyState(j);
    if (j.errors && j.errors.length) notice(j.errors.map((e) => `${e.file}: ${e.message}`).join("  "));
    afterDataChange();
  } catch (e) { notice(e.message); }
}

async function removeTable(name) {
  try { applyState(await api(`/api/tables/${encodeURIComponent(name)}`, { method: "DELETE" })); afterDataChange(); }
  catch (e) { notice(e.message); }
}

async function previewTable(t) {
  try {
    const p = await api(`/api/tables/${encodeURIComponent(t.name)}/preview`);
    $("#preview-title").textContent = t.name;
    $("#preview-meta").textContent = `First ${p.rows.length} of ${t.rows.toLocaleString()} rows. Columns: ` +
      t.columns.map((c) => `${c.name} (${c.type.toLowerCase()})`).join(", ");
    fillTable($("#preview-table"), p.columns, p.rows);
    $("#preview").showModal();
  } catch (e) { notice(e.message); }
}

// ---------------------------------------------------------------- asking
function clearResult() {
  state.chart = null; state.inputMsg = ""; $("#chart").replaceChildren(); $("#result").hidden = true; $("#sql-box").hidden = true; $("#sql").textContent = "";
  $("#log").replaceChildren(); setStatus("");
}

function logLine(text, bad = false) { $("#log").append(el("li", bad ? { class: "bad" } : {}, text)); }

function handleEvent(ev) {
  switch (ev.type) {
    case "context":
      logLine(`Follow-up: reading this together with your previous question, "${ev.previous_question}"`); break;
    case "attempt":
      state.sqlRaw = "";
      $("#sql-box").hidden = false; $("#sql-box").open = true; $("#sql").textContent = "";
      setStatus(ev.retry ? `Fixing the query (attempt ${ev.n})…` : "Writing SQL…", "busy");
      break;
    case "token":
      state.sqlRaw += ev.text; $("#sql").textContent = state.sqlRaw; break;
    case "sql":
      $("#sql").textContent = ev.sql || "(no SQL returned)"; setStatus("Running the query…", "busy"); break;
    case "error": {
      const why = { guard: "Blocked, only read-only SELECT queries are allowed", execute: "DuckDB error",
                    model: "Model problem", input: "" }[ev.stage] || "Error";
      if (ev.stage === "input") { state.inputMsg = ev.message; break; }      // shown as the status line when the run ends
      const msg = `${why}: ${ev.message}`;
      logLine(`Attempt ${ev.attempt || ""}`.trim() + (ev.attempt ? " failed. " : " ") + msg + (ev.will_retry ? " Retrying…" : ""), true);
      break;
    }
    case "result":
      state.columns = ev.columns; state.rows = ev.rows;
      fillTable($("#result-table"), ev.columns, ev.rows.slice(0, SHOW_ROWS));
      $("#result-info").textContent = `${ev.n_rows.toLocaleString()} row${ev.n_rows === 1 ? "" : "s"}` +
        (ev.n_rows > SHOW_ROWS ? ` (showing first ${SHOW_ROWS}; the download has all of them)` : "") +
        (ev.truncated ? ". Result was capped, ask a narrower question to see the rest" : "");
      state.chart = chartShape(ev.columns, ev.rows);
      $("#views").hidden = !state.chart;
      if (state.chart) drawChart(ev.columns, ev.rows, state.chart);
      showView(state.chart && ev.columns.length === 2 ? "chart" : "table");   // plain label + number results open as a chart
      $("#result").hidden = false;
      break;
    case "done": {
      const bits = [`${ev.secs} s`];
      if (ev.tok_s) bits.push(`${ev.tok_s} tokens/s`);
      if (ev.ok) {
        api("/api/history").then((h) => renderHistory(h.history)).catch(() => {});
        setStatus("Done" + (ev.self_corrected ? ` (self-corrected on attempt ${ev.attempts})` : "") + " · " + bits.join(" · "), "ok");
      } else {
        setStatus(state.inputMsg || "Could not answer this question. Try rephrasing it or naming the columns.", "bad");
      }
      break;
    }
  }
}

async function ask() {
  const question = $("#question").value.trim();
  if (!question || state.running) return;
  clearResult();
  state.lastQuestion = question;
  state.running = true; state.controller = new AbortController(); updateControls();
  setStatus("Starting…", "busy");
  try {
    const res = await fetch("/api/ask", {
      method: "POST", headers: { "Content-Type": "application/json" }, signal: state.controller.signal,
      body: JSON.stringify({ question, glossary: $("#glossary").value }),
    });
    if (!res.ok) throw new Error(`Request failed (${res.status})`);
    const reader = res.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const chunk = buf.slice(0, i); buf = buf.slice(i + 2);
        if (chunk.startsWith("data: ")) handleEvent(JSON.parse(chunk.slice(6)));
      }
    }
  } catch (e) {
    if (e.name === "AbortError") setStatus("Stopped.", "");
    else setStatus(e.message, "bad");
  } finally {
    state.running = false; state.controller = null; updateControls();
  }
}

// ---------------------------------------------------------------- CSV download
function csvCell(v) {
  if (v === null || v === undefined) return "";
  let s = String(v);
  if (typeof v === "string" && /^[=+\-@\t\r]/.test(s)) s = "'" + s;     // stop spreadsheet formula injection
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

function downloadCsv() {
  const lines = [state.columns.map(csvCell).join(",")].concat(state.rows.map((r) => r.map(csvCell).join(",")));
  const blob = new Blob(["﻿" + lines.join("\r\n")], { type: "text/csv;charset=utf-8" });
  const a = el("a", { href: URL.createObjectURL(blob), download: "ducktalk-result.csv" });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

// ---------------------------------------------------------------- wiring
function init() {
  $("#btn-demo").addEventListener("click", loadDemo);
  $("#btn-upload").addEventListener("click", () => $("#file-input").click());
  $("#file-input").addEventListener("change", (e) => { uploadFiles(e.target.files); e.target.value = ""; });
  $("#btn-clear").addEventListener("click", async () => { applyState(await api("/api/reset", { method: "POST" })); clearResult(); });
  $("#btn-ask").addEventListener("click", ask);
  $("#btn-stop").addEventListener("click", () => state.controller && state.controller.abort());
  $("#btn-csv").addEventListener("click", downloadCsv);
  $("#view-table").addEventListener("click", () => showView("table"));
  $("#view-chart").addEventListener("click", () => showView("chart"));
  $("#btn-clear-history").addEventListener("click", () => { api("/api/history", { method: "DELETE" }).then((h) => renderHistory(h.history)); });
  $("#btn-copy").addEventListener("click", (e) => {
    e.preventDefault();
    navigator.clipboard.writeText($("#sql").textContent).then(() => { e.target.textContent = "Copied"; setTimeout(() => (e.target.textContent = "Copy"), 1200); });
  });
  $("#question").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(); } });

  const dz = $("#dropzone");
  ["dragenter", "dragover"].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.add("over"); }));
  dz.addEventListener("dragleave", (e) => { if (!dz.contains(e.relatedTarget)) dz.classList.remove("over"); });
  dz.addEventListener("drop", (e) => { e.preventDefault(); dz.classList.remove("over"); uploadFiles(e.dataTransfer.files); });

  api("/api/examples").then(({ examples }) => {
    examples.forEach((q) => {
      const b = el("button", { type: "button" }, q);
      b.addEventListener("click", () => { $("#question").value = q; $("#question").focus(); });
      $("#chips").append(b);
    });
  });
  api("/api/tables").then(applyState).catch(() => {});
  api("/api/health").then((h) => { $("#foot-text").textContent = `DuckTalk ${h.version} · fine-tuned Qwen3-4B · DuckDB · runs fully offline`; }).catch(() => {});
  refreshHealth(); setInterval(refreshHealth, 5000);
}

init();
