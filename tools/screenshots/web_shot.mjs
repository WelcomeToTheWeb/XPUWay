// The README's web page screenshots, through the router: a chat with its answer, then the Monitor's Overview and XPUs
// while three chats decode.  Headless Chrome over the DevTools protocol, a fresh profile (no saved chats); the
// Requests view is never opened (it holds people's prompts).
//   node tools/screenshots/web_shot.mjs [OUTDIR]     (default docs/screenshots; CHROME=, BASE=, MODEL= to change)
// --no-sandbox: Ubuntu's AppArmor blocks Chrome's sandbox; it opens only this machine's own page.
import { spawn } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { readdirSync, existsSync } from "node:fs";
const OUT = process.argv[2] || join(dirname(fileURLToPath(import.meta.url)), "../../docs/screenshots");
const MODEL = process.env.MODEL || "WebAI-Max";
const BASE = process.env.BASE || "http://127.0.0.1:32123";
const PW = process.env.HOME + "/.cache/ms-playwright";
const CHROME = process.env.CHROME || (existsSync(PW) && readdirSync(PW).filter(d => d.startsWith("chromium_headless_shell"))
  .map(d => `${PW}/${d}/chrome-headless-shell-linux64/chrome-headless-shell`).find(existsSync)) || "chromium";
const W = 1440, H = 1000, PORT = 9339;
const prof = mkdtempSync(join(process.env.SCRATCH || tmpdir(), "chrome-"));
const ch = spawn(CHROME, [`--remote-debugging-port=${PORT}`, `--user-data-dir=${prof}`, `--window-size=${W},${H}`,
  "--hide-scrollbars", "--no-first-run", "--no-sandbox", "about:blank"], { stdio: "ignore" });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let tgt;
for (let i = 0; i < 50 && !tgt; i++) {
  try { tgt = (await (await fetch(`http://127.0.0.1:${PORT}/json`)).json()).find(t => t.type === "page"); } catch {}
  if (!tgt) await sleep(200);
}
const ws = new WebSocket(tgt.webSocketDebuggerUrl);
await new Promise(r => ws.addEventListener("open", r, { once: true }));
let id = 0; const wait = new Map();
ws.addEventListener("message", e => { const m = JSON.parse(e.data); if (m.id && wait.has(m.id)) { wait.get(m.id)(m); wait.delete(m.id); } });
const cdp = (method, params = {}) => new Promise(r => { const i = ++id; wait.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const js = async expr => (await cdp("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true })).result?.result?.value;
async function shot(name) {
  const r = await cdp("Page.captureScreenshot", { format: "png" });
  writeFileSync(join(OUT, name), Buffer.from(r.result.data, "base64")); console.log("wrote", name);
}
await cdp("Page.enable");
await cdp("Emulation.setDeviceMetricsOverride", { width: W, height: H, deviceScaleFactor: 1, mobile: false });
await cdp("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: process.env.SCHEME || "dark" }] });
await cdp("Page.navigate", { url: BASE + "/" }); await sleep(4000);
// chat
await js(`(() => { const t = document.getElementById("input"); t.focus(); return true; })()`);
await cdp("Input.insertText", { text: process.env.PROMPT || "Write a Python function that checks whether a number is prime, and explain how it works in a few sentences." });
await sleep(300);
await js(`document.getElementById("send-btn").click()`);
for (let i = 0; i < 90; i++) {           // until the answer stops growing
  await sleep(1000);
  const busy = await js(`!!document.querySelector(".streaming, [data-streaming='true'], .is-streaming") || document.getElementById("send-btn").classList.contains("stop") || /stop/i.test(document.getElementById("send-btn").getAttribute("aria-label")||"")`);
  if (i > 4 && !busy) break;
}
await sleep(1500);
await js(`(() => { const u = [...document.querySelectorAll("[class*=user], .msg-user, .message.user")].pop(); if (u) u.scrollIntoView({block: "start"}); return !!u; })()`);
await sleep(800); await shot("web-chat.png");
const ask = q => fetch(BASE + "/v1/chat/completions", { method: "POST", headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ model: MODEL, max_tokens: 2500, messages: [{ role: "user", content: q }] }) }).catch(() => {});
const bg = ["Write a long, detailed guide to brewing coffee at home.", "Explain in depth how GPUs run neural networks.",
            "Write a detailed history of the printing press."].map(ask);
await js(`location.hash = "#monitor"`); await sleep(14000);
for (const [hash, name] of [["#monitor", "web-monitor.png"], ["#monitor/xpus", "web-xpus.png"]]) {
  await js(`location.hash = "${hash}"`); await sleep(4000); await shot(name);
}
await Promise.all(bg);
ws.close(); ch.kill();
