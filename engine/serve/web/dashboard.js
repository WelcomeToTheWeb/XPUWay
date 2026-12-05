// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// serve/web/dashboard.js - the Monitor tab's dashboard parts (XPUWay): every card (GET /api/xpu, serve/xpu_stats.py) on
// XPUs, and every stream running at once (/metrics live.slots, from app.js' own poll) on Overview.  Loaded after app.js;
// it reads app.js' lastMetrics and headers() and works only while the Monitor tab is open.  Everything is inside one
// function: app.js has names of its own ($, esc, fmt, spark, ...) in the page's global scope.
"use strict";
/* global lastMetrics, headers, health */
(() => {
const $ = (id) => document.getElementById(`d-${id}`);
const HIST = 120;
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"})[c]);
const num = (v) => typeof v === "number" && isFinite(v);
const fmt = (v, d = 0) => (num(v) ? v.toLocaleString(undefined, {minimumFractionDigits: d, maximumFractionDigits: d}) : "–");
const gib = (b, d = 1) => (num(b) ? fmt(b / 1073741824, d) : "–");
const kfmt = (n) => (!num(n) ? "–" : n >= 1e6 ? `${fmt(n / 1e6, 1)}M` : n >= 1e4 ? `${fmt(n / 1e3, 0)}k` : n >= 1e3 ? `${fmt(n / 1e3, 1)}k` : fmt(n));
const rate = (bps) => (!num(bps) ? "–" : bps >= 1e9 ? `${fmt(bps / 1e9, 1)} GB/s` : bps >= 1e6 ? `${fmt(bps / 1e6, 1)} MB/s` : `${fmt(bps / 1e3, 0)} kB/s`);
const dur = (s) => (!num(s) ? "–" : s < 60 ? `${fmt(s, 1)} s` : s < 3600 ? `${Math.floor(s / 60)}m ${Math.round(s % 60)}s` : `${Math.floor(s / 3600)}h ${Math.round((s % 3600) / 60)}m`);
const color = (i) => `var(--s${(i % 8) + 1})`;
const pct = (v, max) => (num(v) && max ? Math.max(0, Math.min(100, (100 * v) / max)) : 0);
function text(id, v) { const el = $(id); if (el && el.textContent !== String(v)) el.textContent = v; }
function html(id, v) { const el = $(id); if (el && el.innerHTML !== v) el.innerHTML = v; }
const ROLE = {text: "text model", image: "images", helper: "helper", prefill: "prefill", decode: "decode"};
const open = () => !document.getElementById("view-monitor").hidden;
const partOpen = (name) => open() && !document.getElementById(`mon-${name}`).hidden;

let metric = "compute";
try { metric = localStorage.getItem("xestrata.dash.metric") || "compute"; } catch (e) { /* storage blocked */ }
$("metric").value = metric;
$("metric").onchange = () => { metric = $("metric").value; try { localStorage.setItem("xestrata.dash.metric", metric); } catch (e) { /* ignore */ } redraw(); };

async function get(path) {
  const r = await fetch(path, {headers: headers(), cache: "no-store"});     // app.js' headers(): the API key it keeps
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json();
}

// ------------------------------------------------------------------ charts
// a line (or stacked area) chart over the last HIST samples, one axis, with a crosshair and a tooltip
function lineChart(box, series, {unit = "", max = null, stacked = false, digits = 0, floor = 1} = {}) {
  const W = Math.max(280, box.clientWidth || 600), H = 220, L = 44, R = 8, T = 8, B = 22;
  const n = Math.max(2, ...series.map((s) => s.values.length));
  const sums = Array.from({length: n}, (_, i) => series.reduce((a, s) => a + (s.values[i - (n - s.values.length)] || 0), 0));
  const peak = stacked ? Math.max(...sums, 0) : Math.max(0, ...series.flatMap((s) => s.values.filter(num)));
  let top = max ?? Math.max(peak * 1.15, floor);
  if (!top || top <= 0) top = 1;
  const step = niceStep(top / 4);
  top = Math.ceil(top / step) * step;
  const x = (i) => L + (i / (n - 1)) * (W - L - R);
  const y = (v) => T + (1 - Math.min(v, top) / top) * (H - T - B);
  let grid = "", axis = "";
  for (let v = 0; v <= top + 1e-9; v += step) {
    grid += `<line x1="${L}" x2="${W - R}" y1="${y(v).toFixed(1)}" y2="${y(v).toFixed(1)}"/>`;
    axis += `<text x="${L - 6}" y="${(y(v) + 3).toFixed(1)}" text-anchor="end">${esc(fmt(v, step % 1 ? (step * 10) % 1 ? 2 : 1 : 0))}</text>`;
  }
  axis += `<text x="${L}" y="${H - 6}">−${n - 1}s</text><text x="${W - R}" y="${H - 6}" text-anchor="end">now</text>`;
  const base = new Array(n).fill(0);
  let paths = "";
  for (const s of series) {
    const off = n - s.values.length;
    const pts = [];
    for (let i = 0; i < n; i++) {
      const v = i < off ? null : s.values[i - off];
      if (!num(v)) { pts.push(null); continue; }
      const lo = stacked ? base[i] : 0;
      pts.push([x(i), y(lo + v), y(lo)]);
      if (stacked) base[i] += v;
    }
    const runs = [];
    let run = [];
    for (const p of pts) { if (p) run.push(p); else if (run.length) { runs.push(run); run = []; } }
    if (run.length) runs.push(run);
    for (const r of runs) {
      const line = r.map((p, i) => `${i ? "L" : "M"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join("");
      if (stacked) {
        const back = r.slice().reverse().map((p) => `L${p[0].toFixed(1)},${p[2].toFixed(1)}`).join("");
        paths += `<path d="${line}${back}Z" fill="${s.color}" opacity=".55"/>`;
      }
      paths += `<path d="${line}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
    }
  }
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="${esc(series.map((s) => s.name).join(", "))}">
    <g class="grid">${grid}</g><g class="axis">${axis}</g>${paths}<line class="hair" y1="${T}" y2="${H - B}" visibility="hidden"/>
    <rect x="${L}" y="0" width="${W - L - R}" height="${H}" fill="transparent"/></svg><div class="tip" hidden></div>`;
  const svg = box.querySelector("svg"), hair = box.querySelector(".hair"), tip = box.querySelector(".tip");
  svg.addEventListener("mousemove", (e) => {
    const rc = svg.getBoundingClientRect();
    const px = ((e.clientX - rc.left) / rc.width) * W;
    const i = Math.max(0, Math.min(n - 1, Math.round(((px - L) / (W - L - R)) * (n - 1))));
    hair.setAttribute("x1", x(i)); hair.setAttribute("x2", x(i)); hair.setAttribute("visibility", "visible");
    let rows = series.map((s) => {
      const v = s.values[i - (n - s.values.length)];
      return `<div class="tr"><i class="swatch" style="background:${s.color};margin:0"></i>${esc(s.name)}<b>${num(v) ? esc(fmt(v, digits)) : "–"} ${esc(unit)}</b></div>`;
    }).join("");
    if (stacked) rows += `<div class="tr muted">Total<b>${esc(fmt(sums[i], digits))} ${esc(unit)}</b></div>`;
    tip.innerHTML = `<div class="muted">${n - 1 - i ? `${n - 1 - i} s ago` : "now"}</div>${rows}`;
    tip.hidden = false;
    const left = ((x(i) / W) * rc.width);
    tip.style.left = `${Math.min(rc.width - tip.offsetWidth - 4, Math.max(0, left + 12))}px`;
    tip.style.top = "8px";
  });
  svg.addEventListener("mouseleave", () => { hair.setAttribute("visibility", "hidden"); tip.hidden = true; });
}
function niceStep(raw) {
  const p = Math.pow(10, Math.floor(Math.log10(raw || 1)));
  const f = raw / p;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10) * p;
}
function spark(values, max, c) {
  const v = values.map((x) => (num(x) ? x : 0));
  if (v.length < 2) return "";
  const top = Math.max(max || 0, ...v, 1);
  const pts = v.map((val, i) => `${((i / (v.length - 1)) * 100).toFixed(2)},${(30 - (val / top) * 27).toFixed(2)}`);
  return `<svg viewBox="0 0 100 32" preserveAspectRatio="none" aria-hidden="true"><path d="M0,32L${pts.join("L")}L100,32Z" fill="${c}" opacity=".15"/>
    <path d="M${pts.join("L")}" fill="none" stroke="${c}" stroke-width="1.6" vector-effect="non-scaling-stroke" stroke-linejoin="round"/></svg>`;
}

// ------------------------------------------------------------------ state

let xpu = null, met = null, lastOk = 0, xpuErr = "";
// XPUWay's router: every running model (GET api/router) and each one's /metrics (X-XPUWay-Model picks it); empty when
// the page is served by a model's own port
let routed = [], routedAt = 0;
const others = new Map();   // model id -> {met, err}
const slotHist = new Map();   // slot -> {rate: [...], prev: {gen, t}, ema}
const totalHist = [];

function trackSlots(slots, now) {
  for (const s of slots) {
    let h = slotHist.get(s.slot);
    if (!h) { h = {rate: [], prev: null, ema: 0}; slotHist.set(s.slot, h); }
    let r = 0;
    if (s.state !== "idle" && num(s.generated)) {
      if (h.prev && s.generated >= h.prev.gen && now > h.prev.t) r = (s.generated - h.prev.gen) / (now - h.prev.t);
      h.prev = {gen: s.generated, t: now};
      h.ema = h.ema ? 0.5 * h.ema + 0.5 * r : r;
    } else {
      h.prev = null; h.ema = 0;
    }
    h.rate.push(s.state === "idle" ? 0 : Math.round(h.ema * 10) / 10);
    if (h.rate.length > HIST) h.rate.shift();
  }
}
// the slots, or one lane for a server without parallel slots
function slotsOf(live) {
  if (Array.isArray(live.slots) && live.slots.length) return live.slots;
  if (live.state === "generating" || live.state === "reading")
    return [{slot: 0, state: live.state === "reading" ? "reading" : "decoding", prompt_tokens: live.prompt_tokens,
             generated: live.generated, elapsed_s: live.elapsed_s, tok_s: live.tok_s}];
  return [{slot: 0, state: "idle", held_tokens: 0}];
}


// the card's entry in /metrics hardware.gpus (its roles, layer split stage and replica), by PCI address
function gpuOf(c) { return ((met && met.hardware && met.hardware.gpus) || []).find((x) => x.pci === c.pci) || null; }

// once a second while the Monitor is open: the streams from app.js' last /metrics, and the cards (the server samples
// their history only while someone asks)
let seen = null;
async function tick() {
  if (!open()) return;
  const now = performance.now() / 1000;
  if (lastMetrics && lastMetrics !== seen) {
    seen = met = lastMetrics; lastOk = Date.now();
    const slots = slotsOf(met.live || {});
    trackSlots(slots, now);
    totalHist.push(slots.reduce((a, s) => a + ((slotHist.get(s.slot) || {}).ema || 0), 0));
    if (totalHist.length > HIST) totalHist.shift();
  }
  if (!partOpen("requests")) {
    try { xpu = await get("api/xpu"); xpuErr = ""; } catch (e) { xpuErr = e.message; }
  }
  if (partOpen("overview")) await readModels();
  $("error").hidden = !xpuErr;
  if (xpuErr) text("error", `XPU figures unavailable: ${xpuErr}`);
  redraw();
}
function loop() { tick().catch(() => {}).finally(() => setTimeout(loop, 1000)); }

function redraw() {
  if (!open()) return;
  if (met && partOpen("overview")) { renderKpis(); renderLanes(); renderThroughput(); }
  if (partOpen("overview")) { renderModels(); renderModel(); renderXpuRows(); }
  if (met && partOpen("xpus")) renderSystem();
  if (xpu && partOpen("xpus")) { renderCards(); renderTimeline(); }
  if (partOpen("overview")) renderPowerVram();
  text("updated", lastOk ? `Updated ${new Date(lastOk).toLocaleTimeString()}.` : "");
}

// ------------------------------------------------------------------ the summary
function renderKpis() {
  const live = met.live || {}, t = met.totals || {}, cc = met.conversation_cache || {};
  const slots = slotsOf(live);
  const busy = slots.filter((s) => s.state !== "idle").length;
  const par = live.parallel || slots.length;
  html("k-streams", `${busy}<small>/ ${par}</small>`);
  text("k-streams-s", `${live.queued || 0} queued · ${live.waiting || 0} waiting · ${live.admitting || 0} admitting`);
  const agg = totalHist[totalHist.length - 1] || 0;
  const avg = t.decode_ms ? t.output_tokens / (t.decode_ms / 1000) : null;
  html("k-decode", `${fmt(agg, 1)}<small>t/s</small>`);
  text("k-decode-s", avg ? `run average ${fmt(avg, 1)} t/s per stream` : "no requests yet");
  const read = Math.max(0, (t.prompt_tokens || 0) - (t.reused || 0));
  const pre = t.prompt_ms ? read / (t.prompt_ms / 1000) : null;
  const preNow = live.prefill_tok_s_mean;
  html("k-prefill", `${fmt(num(preNow) && preNow > 0 ? preNow : pre, 0)}<small>t/s</small>`);
  text("k-prefill-s", num(preNow) && preNow > 0 ? "this request" : pre ? `run average · ${kfmt(read)} read` : "–");
  html("k-req", fmt(t.requests || 0));
  text("k-req-s", `${kfmt(t.output_tokens)} tokens out · since ${t.since ? new Date(t.since * 1000).toLocaleTimeString() : "–"}`);
  const reuse = t.prompt_tokens ? (100 * (t.reused || 0)) / t.prompt_tokens : null;
  html("k-reuse", `${fmt(reuse, 1)}<small>%</small>`);
  text("k-reuse-s", `${kfmt(t.reused)} of ${kfmt(t.prompt_tokens)} prompt tokens · ${cc.parked ?? 0} parked`);
  const acc = t.drafts_offered ? (100 * t.drafts_accepted) / t.drafts_offered : null;
  html("k-draft", acc == null ? "–" : `${fmt(acc, 1)}<small>%</small>`);
  text("k-draft-s", t.drafts_offered ? `${kfmt(t.drafts_accepted)} of ${kfmt(t.drafts_offered)} drafted tokens` : "speculative decode off or unused");
}
function renderPowerVram() {
  const cards = (xpu && xpu.cards) || [];
  if (cards.length) {
    const w = cards.reduce((a, c) => a + (c.power || 0), 0);
    html("k-power", `${fmt(w)}<small>W</small>`);
    text("k-power-s", cards.map((c) => `xpu${c.index} ${fmt(c.power)} W`).join(" · "));
    const used = cards.reduce((a, c) => a + (c.mem_used || 0), 0), tot = cards.reduce((a, c) => a + (c.mem_total || 0), 0);
    html("k-vram", `${gib(used)}<small>/ ${gib(tot, 0)} GiB</small>`);
    text("k-vram-s", cards.map((c) => `xpu${c.index} ${fmt(pct(c.mem_used, c.mem_total))}%`).join(" · "));
  } else if (met && met.hardware) {
    const hw = met.hardware;
    html("k-power", `${fmt(hw.gpu_power)}<small>W</small>`); text("k-power-s", "the server's card only");
    html("k-vram", `${gib(hw.gpu_mem_used)}<small>/ ${gib(hw.gpu_mem_total, 0)} GiB</small>`); text("k-vram-s", "the server's card only");
  }
}

// ------------------------------------------------------------------ Overview's model list (the router's models)
async function readModels() {
  if (Date.now() - routedAt > 10000) {
    routedAt = Date.now();
    try {
      const r = await fetch("api/router", {cache: "no-store"});
      routed = r.ok ? ((await r.json()).models || []) : [];
    } catch (e) { routed = []; }
  }
  if (routed.length < 2) return;
  await Promise.all(routed.filter((m) => !m.current).map(async (m) => {
    try {
      const r = await fetch("metrics", {headers: {...headers(), "X-XPUWay-Model": m.id}, cache: "no-store"});
      others.set(m.id, r.ok ? {met: await r.json(), err: ""}
                            : {met: null, err: r.status === 401 ? "needs its API key (About > Settings)" : `HTTP ${r.status}`});
    } catch (e) { others.set(m.id, {met: null, err: e.message}); }
  }));
}
// each model's metrics: the page's own from app.js, the others' from readModels
function metricsOf(m) { return m.current ? {met, err: ""} : (others.get(m.id) || {met: null, err: "reading…"}); }
function renderModels() {
  const panel = document.getElementById("d-models-panel");
  panel.hidden = routed.length < 2;
  if (panel.hidden) return;
  let busyAll = 0, rateAll = 0;
  html("models", routed.map((m) => {
    const {met: mm, err} = metricsOf(m);
    const live = (mm && mm.live) || {}, eng = (mm && mm.engine) || {}, t = (mm && mm.totals) || {};
    const slots = slotsOf(live), par = live.parallel || slots.length || eng.batch_slots || 0;
    const busy = slots.filter((s) => s.state !== "idle").length;
    const st = mm ? (live.loading ? "loading" : live.state || "idle") : "unknown";
    const rate = num(live.tok_s) && st !== "idle" ? live.tok_s : 0;
    busyAll += busy; rateAll += rate;
    const cards = ((mm && mm.hardware && mm.hardware.gpus) || []).map((g) => {
      const c = ((xpu && xpu.cards) || []).find((x) => x.pci === g.pci);
      return c ? `xpu${c.index}` : g.pci;
    });
    const word = {idle: "idle", generating: "generating", reading: "reading", queued: "queued", loading: "loading",
                  error: "error", unloaded: "unloaded", unknown: "–"}[st] || st;
    return `<div class="mrow${m.current ? " cur" : ""}" title="${m.current ? "This page talks to this model; the parts below are its" : ""}">
      <span class="mrow__dot" data-s="${esc(st)}"></span>
      <span class="mrow__name" title="${esc(m.label || m.id)}">${esc(m.label || m.id)}</span>
      <span class="mrow__state" data-s="${esc(st)}">${esc(word)}${rate ? ` ${fmt(rate, 1)} t/s` : ""}</span>
      <span class="mrow__f">${mm ? `${busy}/${par} busy` : esc(err)}</span>
      <span class="mrow__f">${mm ? `${kfmt(eng.max_context || eng.context)} context` : ""}</span>
      <span class="mrow__f">${mm ? `${fmt(t.requests || 0)} requests` : ""}</span>
      <span class="mrow__f mono">${esc(cards.join(" + "))} :${esc(m.port)}</span>
      ${m.current ? `<span class="mrow__cur">shown below</span>` : `<span></span>`}
    </div>`;
  }).join(""));
  text("models-sum", `${routed.length} running · ${busyAll} busy${rateAll ? ` · ${fmt(rateAll, 1)} t/s` : ""}`);
}
// the model on each card, from every model's /metrics (the router's list), else this server's alone
function cardModels() {
  const out = new Map();
  for (const m of routed.length > 1 ? routed : []) {
    const mm = metricsOf(m).met;
    for (const g of (mm && mm.hardware && mm.hardware.gpus) || []) out.set(g.pci, [...(out.get(g.pci) || []), m]);
  }
  return out;
}

// ------------------------------------------------------------------ Overview's XPU rows (the terminal UI's Running view)
// the model's name over the state (XPUWay's label: alias · model quant), when the server was started by xpuway
function renderModel() {
  const el = document.getElementById("d-model");
  const name = typeof health === "object" && health ? health.model_label || "" : "";
  if (el.textContent !== name) el.textContent = name;
  el.hidden = !name;
}
// one meter: the label, a bar, the value, the last two minutes; amber and red only when the value calls for it
function meter(label, p, value, hist, max, cls = "") {
  return `<div class="xm"><span class="xm__l">${esc(label)}</span><span class="xm__track"><i class="${cls}" style="width:${p.toFixed(1)}%"></i></span>
    <span class="xm__v">${value}</span><span class="xm__spark">${spark(hist || [], max, "var(--st-accent)")}</span></div>`;
}
function renderXpuRows() {
  const cards = (xpu && xpu.cards) || [];
  text("xrows-src", cards.length ? (xpu.source === "xpumd" ? "from xpumd" : `from ${xpu.source}`) : "");
  if (!xpu) return;
  const byCard = cardModels();
  if (!cards.length) { html("xrows", `<div class="muted">No Intel GPU found.</div>`); }
  else {
    html("xrows", cards.map((c) => {
      const h = (xpu.history || {})[c.pci] || {};
      const g = gpuOf(c);
      const roles = ((g && g.roles) || []).map((r) => ROLE[r] || r);
      if (!roles.length && c.role) roles.push(c.layers && c.layers !== "all" ? `layers ${c.layers}` : "text model");
      // with the router: the model(s) on the card by name; else whether this server uses it
      const on = byCard.get(c.pci) || [];
      const use = on.length ? on.map((m) => m.label || m.id).join(", ")
        : roles.length ? `this server: ${roles.join(", ")}` : byCard.size ? "free" : "another server, or free";
      if (on.length && !roles.length) roles.push("model");
      const below = c.link_max_gen && (c.link_gen < c.link_max_gen || c.link_width < c.link_max_width);
      const link = c.link_gen ? `Gen${c.link_gen} x${c.link_width}${below ? ` of Gen${c.link_max_gen} x${c.link_max_width}` : ""}` : "";
      const load = num(c.compute) ? c.compute : c.busy;
      const vram = pct(c.mem_used, c.mem_total);
      const temp = `${fmt(c.temp)}°C${num(c.mem_temp) ? ` <span class="muted">(memory ${fmt(c.mem_temp)}°C)</span>` : ""}`;
      return `<div class="xrow">
        <div class="xrow__head"><b>xpu${c.index}</b><span>${esc(c.name || "Intel GPU")}</span><span class="muted mono">${esc(c.pci)}</span>
          ${link ? `<span class="muted${below ? " warn" : ""}">${esc(link)}</span>` : ""}<span class="xrow__use${roles.length ? " on" : ""}">${esc(use)}</span></div>
        ${meter("Load", pct(load, 100), `${fmt(load, 1)}%`, (h.compute || []).some(num) ? h.compute : h.busy, 100)}
        ${meter("VRAM", vram, `${gib(c.mem_used)} / ${gib(c.mem_total)} GiB`, (h.mem_used || []).map((b) => (num(b) ? b / 1073741824 : b)),
                (c.mem_total || 0) / 1073741824, tone(vram, 92, 98))}
        ${meter("Power", pct(c.power, powerLimit(c)), `${fmt(c.power)} W`, h.power, powerLimit(c))}
        <div class="xrow__foot"><span>${temp}</span><span>${fmt(c.freq)} / ${fmt(c.freq_max)} MHz</span>
          <span>compute ${fmt(c.compute)}% · copy ${fmt(c.copy)}%</span></div>
      </div>`;
    }).join(""));
  }
  const hw = (met && met.hardware) || {};
  const ram = pct(hw.ram_used, hw.ram_total);
  html("xrows-ram", num(hw.ram_total) ? `<div class="xm"><span class="xm__l">RAM</span><span class="xm__track"><i class="${tone(ram, 85, 93)}" style="width:${ram.toFixed(1)}%"></i></span>
    <span class="xm__v">${gib(hw.ram_used, 0)} / ${gib(hw.ram_total, 0)} GiB</span><span class="xm__spark"></span></div>` : "");
}

// ------------------------------------------------------------------ XPU cards
function tone(v, warn, bad) { return v >= bad ? "bad" : v >= warn ? "warn" : ""; }
function bar(label, value, p, cls = "") {
  return `<div class="bar"><div class="bl"><span>${esc(label)}</span><span>${value}</span></div><div class="track1"><div class="fill ${cls}" style="width:${p.toFixed(1)}%"></div></div></div>`;
}
// the card's power limit as the server reports it (its own card), else the highest reading seen
function powerLimit(c) {
  const g = ((met && met.hardware && met.hardware.gpus) || []).find((x) => x.pci === c.pci);
  if (g && g.power_limit) return g.power_limit;
  const lim = ((met && met.hardware && met.hardware.gpus) || []).map((x) => x.power_limit).find(Boolean);
  return lim || Math.max(c.power || 0, ...((((xpu.history || {})[c.pci] || {}).power) || []).filter(num), 1);
}
function renderCards() {
  const cards = xpu.cards || [];
  text("xpu-src", cards.length ? `${cards.length} card${cards.length > 1 ? "s" : ""} · source: ${xpu.source === "xpumd" ? "XPU Manager (xpumd)" : xpu.source}` : "");
  if (!cards.length) { html("cards", `<div class="panel muted">No Intel GPU found.</div>`); return; }
  const out = cards.map((c) => {
    const h = (xpu.history || {})[c.pci] || {};
    // the ring: the busiest engine class (xpumd's "all" reads far below the compute engine's figure under decode)
    const [ringName, busy] = [["compute", c.compute], ["copy", c.copy], ["render", c.render], ["media", c.media], ["busy", c.busy]]
      .filter(([, v]) => num(v)).reduce((a, b) => (b[1] > a[1] ? b : a), ["busy", 0]);
    const C = 2 * Math.PI * 50;
    const tags = [];
    const g = gpuOf(c);
    const roles = (g && g.roles) || [];
    for (const r of roles) tags.push(`<span class="tag${(g.active || []).includes(r) ? " ok" : ""}">${esc(ROLE[r] || r)}</span>`);
    if (g && g.stage != null) tags.push(`<span class="tag" title="Its share of the layers">stage ${g.stage + 1}${c.layers && c.layers !== "all" ? ` · layers ${esc(c.layers)}` : ""}</span>`);
    else if (c.role && c.layers && c.layers !== "all") tags.push(`<span class="tag">layers ${esc(c.layers)}</span>`);
    else if (c.role && !roles.length) tags.push(`<span class="tag ok">text model</span>`);
    if (g && g.replica != null) tags.push(`<span class="tag">replica ${g.replica + 1}</span>`);
    if (!roles.length && !c.role) tags.push(`<span class="tag">not used by this server</span>`);
    if (c.link_gen) {
      // the link the board negotiated; amber when it is below what the card can do (its slot or the root port limits it)
      const below = c.link_max_gen && (c.link_gen < c.link_max_gen || c.link_width < c.link_max_width);
      const why = below ? `The card supports Gen${c.link_max_gen} x${c.link_max_width}; ` +
        (c.link_slot_gen ? `its slot (root port ${c.link_root}) allows Gen${c.link_slot_gen} x${c.link_slot_width}.` : "the link trained lower.") : "Negotiated link.";
      tags.push(`<span class="tag ${below ? "warn" : "info"}" title="${esc(why)}">PCIe Gen${c.link_gen} x${c.link_width}${below ? ` of Gen${c.link_max_gen} x${c.link_max_width}` : ""}</span>`);
    }
    if (c.throttle) tags.push(`<span class="tag warn" title="Frequency throttle">⚠ throttled: ${esc(c.throttle)}</span>`);
    if (c.health) tags.push(`<span class="tag bad">✕ ${esc(c.health)}</span>`);
    const memBwBps = num(c.mem_bw) && c.mem_bw_max ? (c.mem_bw / 100) * c.mem_bw_max : c.mem_io;
    const eng = [["All engines", c.busy], ["Copy", c.copy], ["Render", c.render], ["Media", c.media]]
      .map(([k, v]) => `<div class="fact"><span>${k}</span><b>${fmt(v)}<small>%</small></b></div>`).join("");
    return `<div class="panel xpu">
      <div class="top"><i class="swatch" style="background:${color(c.index)}"></i><div><div class="title">xpu${c.index} · ${esc(c.name || "Intel GPU")}</div>
        <div class="sub">${esc(c.pci)}${c.mem_type ? ` · ${esc(c.mem_type.toUpperCase())}` : ""}</div></div><div class="tags">${tags.join("")}</div></div>
      <div class="xbody">
        <div class="ring" title="The busiest engine class of the card"><svg viewBox="0 0 120 120"><circle class="track" cx="60" cy="60" r="50" fill="none" stroke-width="10"/>
          <circle cx="60" cy="60" r="50" fill="none" stroke="${color(c.index)}" stroke-width="10" stroke-linecap="round" stroke-dasharray="${((busy / 100) * C).toFixed(1)} ${C.toFixed(1)}"/></svg>
          <div class="lbl"><b>${fmt(busy)}%</b><span>${ringName === "busy" ? "busy" : `${ringName} engine`}</span></div></div>
        <div class="bars">
          ${bar("VRAM", `${gib(c.mem_used)} / ${gib(c.mem_total)} GiB`, pct(c.mem_used, c.mem_total), tone(pct(c.mem_used, c.mem_total), 92, 98))}
          ${bar("Memory bandwidth", `${fmt(c.mem_bw, 1)}% · ${rate(memBwBps)}`, num(c.mem_bw) ? c.mem_bw : 0, "info")}
          ${bar("Power", `${fmt(c.power)} W${c.power_pkg ? ` · package ${fmt(c.power_pkg)} W` : ""}`, pct(c.power, powerLimit(c)))}
          ${bar("GPU clock", `${fmt(c.freq)} / ${fmt(c.freq_max)} MHz`, pct(c.freq, c.freq_max), "info")}
          ${bar("GPU temperature", `${fmt(c.temp)} °C`, pct(c.temp, 105), tone(c.temp, 85, 95) || "warn")}
        </div>
      </div>
      <div class="engines">${eng}</div>
      <div class="xfacts">
        <div class="fact" title="Of the negotiated link's ${c.link_gbps ? `${fmt(c.link_gbps, 1)} GB/s` : "bandwidth"} each way"><span>PCIe to XPU</span><b>${rate(c.pcie_rx)}</b></div>
        <div class="fact"><span>PCIe from XPU</span><b>${rate(c.pcie_tx)}</b></div>
        <div class="fact"><span>PCIe link</span><b>${c.link_gbps ? `${fmt(c.link_gbps, 1)}<small>GB/s each way</small>` : "–"}</b></div>
        <div class="fact"><span>Link use</span><b>${c.pcie_max && num(c.pcie_rx) ? `${fmt((100 * Math.max(c.pcie_rx, c.pcie_tx || 0)) / c.pcie_max, 1)}<small>%</small>` : "–"}</b></div>
        <div class="fact"><span>VRAM temp</span><b>${fmt(c.mem_temp)}<small>°C</small></b></div>
        <div class="fact"><span>VR / hotspot</span><b>${fmt(c.vr_temp ?? c.hot_temp)}<small>°C</small></b></div>
      </div>
      <div class="spark" title="Compute engine, last 2 minutes">${spark((h.compute || []).some(num) ? h.compute : h.busy || [], 100, color(c.index))}</div>
    </div>`;
  }).join("");
  html("cards", out);
}
function renderTimeline() {
  const cards = xpu.cards || [];
  const meta = {busy: ["%", 100, 0], compute: ["%", 100, 0], mem_bw: ["%", null, 1], power: ["W", null, 0], temp: ["°C", null, 0],
                pcie_rx: ["MB/s", null, 1], pcie_tx: ["MB/s", null, 1], freq: ["MHz", null, 0], mem_used: ["GiB", null, 1]}[metric] || ["", null, 0];
  const conv = metric.startsWith("pcie") ? (v) => (num(v) ? v / 1e6 : v) : metric === "mem_used" ? (v) => (num(v) ? v / 1073741824 : v) : (v) => v;
  const series = cards.map((c) => ({name: `xpu${c.index}`, color: color(c.index), values: (((xpu.history || {})[c.pci] || {})[metric] || []).map(conv)}));
  lineChart($("xchart"), series, {unit: meta[0], max: metric === "mem_used" ? Math.max(...cards.map((c) => (c.mem_total || 0) / 1073741824)) : meta[1], digits: meta[2],
    floor: {mem_bw: 5, power: 100, temp: 50, pcie_rx: 10, pcie_tx: 10, freq: 1000}[metric] || 1});
  html("xlegend", cards.map((c) => `<span><i style="background:${color(c.index)}"></i>xpu${c.index} · ${esc(c.layers && c.layers !== "all" ? `layers ${c.layers}` : c.name || "")}</span>`).join(""));
}

// ------------------------------------------------------------------ streams
function renderLanes() {
  const live = met.live || {}, eng = met.engine || {};
  const slots = slotsOf(live);
  text("par", `${live.parallel || 1} slot${(live.parallel || 1) > 1 ? "s" : ""}${eng.batch_groups > 1 ? ` · ${eng.batch_groups} pipeline groups` : ""}`);
  html("lanes", slots.map((s) => {
    const h = slotHist.get(s.slot) || {rate: [], ema: 0};
    const st = s.state || "idle";
    const label = st === "idle" ? "idle" : st === "reading" ? "reading" : "decoding";
    const meta = st === "idle" ? (s.held_tokens ? `holds <b>${kfmt(s.held_tokens)}</b> tokens for its next turn` : "empty")
      : `prompt <b>${kfmt(s.prompt_tokens)}</b> · out <b>${kfmt(s.generated)}</b> · ${dur(s.elapsed_s)}${num(s.tok_s) ? ` · avg ${fmt(s.tok_s, 1)} t/s` : ""}`;
    return `<div class="lane"><div class="sl"><i class="swatch" style="background:${color(s.slot)};margin:0"></i>Slot ${s.slot}</div>
      <span class="st" data-s="${esc(label)}">${esc(label)}</span><div class="meta">${meta}</div>
      <div class="rate">${st === "idle" ? `<span class="muted">–</span>` : label === "reading" ? `<span class="muted">prefill…</span>` : `<b>${fmt(h.ema, 1)}</b><small>t/s</small>`}</div></div>`;
  }).join(""));
  html("counters", [["Running", live.running ?? 0], ["Queued", live.queued || 0], ["Waiting for a slot", live.waiting || 0],
                    ["Admitting", live.admitting || 0], ["Outside slots", live.outside_slots || 0]]
    .map(([k, v]) => `<span>${k} <b>${v}</b></span>`).join(""));
}
function renderThroughput() {
  const keys = [...slotHist.keys()].sort((a, b) => a - b);
  const series = keys.map((k) => ({name: `Slot ${k}`, color: color(k), values: slotHist.get(k).rate}));
  lineChart($("tchart"), series, {unit: "t/s", stacked: true, digits: 1, floor: 20});
  html("tlegend", keys.map((k) => `<span><i style="background:${color(k)}"></i>Slot ${k}</span>`).join(""));
}

// ------------------------------------------------------------------ host and engine
function renderSystem() {
  const hw = met.hardware || {}, st = met.hardware_static || {}, eng = met.engine || {}, live = met.live || {};
  text("cpu-t", `${fmt(hw.cpu)}%${st.cpu_name ? ` · ${st.cpu_name.replace(/\(R\)|\(TM\)|Intel |Core /g, "").trim()}` : ""}`);
  $("cpu-b").style.width = `${pct(hw.cpu, 100)}%`;
  text("ram-t", `${gib(hw.ram_used)} / ${gib(hw.ram_total, 0)} GiB`);
  $("ram-b").style.width = `${pct(hw.ram_used, hw.ram_total)}%`;
  $("ram-b").className = `fill ${tone(pct(hw.ram_used, hw.ram_total), 85, 93) || "info"}`;
  const ctx = eng.max_context || eng.context || 0;
  const used = Math.max(0, ...slotsOf(live).map((s) => (s.prompt_tokens || s.held_tokens || 0) + (s.generated || 0)));
  text("ctx-t", ctx ? `${kfmt(used)} / ${kfmt(ctx)} tokens` : "–");
  $("ctx-b").style.width = `${pct(used, ctx)}%`;
  text("disk-t", hw.disk_read_mb == null ? (st.psutil ? "–" : "needs psutil") :
    `${fmt(hw.disk_read_mb, hw.disk_read_mb < 10 ? 1 : 0)} MB/s${hw.disk_write_mb == null ? "" : ` · write ${fmt(hw.disk_write_mb, 1)} MB/s`}`);
  const kv = [["Engine", eng.engine || eng.version], ["KV cache", eng.kv], ["Max context", kfmt(ctx)], ["Parallel slots", eng.batch_slots || live.parallel],
              ["Speculative", eng.spec ? `${eng.spec} drafts${eng.mtp_max ? ` · MTP ${eng.mtp_max}` : ""}` : "off"],
              ["Expert cache", eng.expert_slots ? `${kfmt(eng.expert_slots)} experts · ${gib((eng.expert_cache_mib || 0) * 1048576)} GiB` : "–"],
              ["Experts in RAM", eng.experts_ram], ["PCIe expert share", eng.pcie_frac], ["VRAM free (engine)", eng.vram_free_mib != null ? `${fmt(eng.vram_free_mib)} MiB` : "–"]];
  html("engine-kv", kv.filter(([, v]) => v != null && v !== "").map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join(""));
}

window.xpuwayDash = {redraw: () => { tick().catch(() => {}); }};   // app.js: a Monitor part was opened
addEventListener("resize", () => redraw());
loop();
})();
