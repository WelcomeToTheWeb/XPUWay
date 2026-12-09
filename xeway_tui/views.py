"""Drawing the screens.  Every function here reads the app's state and draws; none of them changes anything (the
input side, app.py, does).  Layout: a header line, a sidebar of sections on the left (the setup's step checklist
while the setup is open), the section on the right, a status line and a footer of the keys that work here."""
import time

from .canvas import bar, clip, fmt_bytes, fmt_dur, spark, wrap
from . import model as M

MIN_W, MIN_H = 80, 24
SECTIONS = [("running", "Running"), ("presets", "Presets"), ("models", "Models"), ("installed", "Installed"),
            ("log", "Log"), ("bench", "Bench")]


def sidebar_w(w: int) -> int:
    return 18 if w >= 110 else 14


def sym(g, kind: str) -> str:
    return {"ok": g.ok, "no": g.no, "part": g.part, "warn": g.warn, "on": g.on, "off": g.off}.get(kind, kind)


# ------------------------------------------------------------------------------------------------------ frame
def draw(app, cv) -> None:
    h, w = cv.h, cv.w
    if w < MIN_W or h < MIN_H:
        msg = [f"XeWay needs at least {MIN_W} x {MIN_H}", f"this terminal is {w} x {h}: make it bigger",
               "q quits"]
        for i, line in enumerate(msg):
            cv.put(h // 2 - 1 + i, max(0, (w - len(line)) // 2), line, "accent" if i == 0 else "mute")
        return
    header(app, cv)
    sb = sidebar_w(w)
    top, bottom = 2, h - 3                        # body rows top..bottom
    if app.wizard is not None:
        wizard_steps(app, cv, top, bottom, sb)
    else:
        sidebar(app, cv, top, bottom, sb)
    cv.vline(top, sb, bottom - top + 1)
    x0, cw = sb + 2, w - sb - 3
    if app.wizard is not None:
        wizard_body(app, cv, top, bottom, x0, cw)
    else:
        {"running": running, "presets": presets, "models": models, "installed": installed,
         "log": log, "bench": bench}[app.section](app, cv, top, bottom, x0, cw)
    status_line(app, cv)
    footer(app, cv)
    if app.overlay is not None:
        overlay(app, cv)


def header(app, cv) -> None:
    g, lv = app.g, app.live_view
    x = cv.put(0, 0, f" {g.chip}XeWay ", "sel")
    x = cv.put(0, x + 1, app.version, "mute")
    crumb = app.crumb()
    if crumb:
        x = cv.put(0, x + 2, crumb, "text")
    bits = []
    snaps = lv["snaps"]
    if lv["error"]:
        bits.append((f"{g.warn} status: {clip(lv['error'], 40)}", "warn"))
    elif not lv["loaded"]:
        bits.append((f"{g.spin[int(time.time() * 8) % len(g.spin)]} reading the cards", "mute"))
    else:
        ready = sum(1 for s in snaps if s["ready"])
        bits.append((f"{g.on} {len(snaps)} running" if snaps else f"{g.off} nothing running",
                     "ok" if snaps and ready == len(snaps) else "warn" if snaps else "mute"))
        for c in lv["cards"]:
            t, p = c.get("temp"), c.get("power")
            hot = isinstance(t, (int, float)) and t >= 90
            bits.append((f"xe{c.get('idx', '?')} {t:.0f}{g.deg}C {p:.0f} W" if isinstance(t, (int, float)) and
                         isinstance(p, (int, float)) else f"xe{c.get('idx', '?')}", "warn" if hot else "mute"))
    text = "  ".join(b for b, _ in bits)
    x = max(x + 2, cv.w - len(text) - 1)
    for b, st in bits:
        x = cv.put(0, x, b, st) + 2
    cv.hline(1, 0, cv.w)


def sidebar(app, cv, top, bottom, sb) -> None:
    g, lv = app.g, app.live_view
    counts = {"running": len(lv["snaps"]), "presets": len(lv["presets"]),
              "installed": len([gr for gr in app.installed_groups() if not gr["base"].get("error")])}
    y = top + 1
    for i, (key, title) in enumerate(SECTIONS):
        n = counts.get(key)
        label = f"{i + 1} {title}"
        cnt = str(n) if n else ""
        on = key == app.section
        lw = sb - 2 - (len(cnt) + 1 if cnt else 0)
        if on and app.focus == "side":
            cv.fill(y, 0, sb, "sel")
            cv.put(y, 1, label, "sel", lw)
            cv.put(y, sb - 1 - len(cnt), cnt, "sel")
        else:
            cv.put(y, 0, g.cur if on else " ", "accent")
            cv.put(y, 1, label, "accent" if on else "text", lw)
            cv.put(y, sb - 1 - len(cnt), cnt, "accent" if on else "mute")
        y += 2 if bottom - top > 16 else 1
    y += 1
    cv.put(y, 1, "n", "key")
    cv.put(y, 3, "new setup", "mute", sb - 4)
    host = app.host_words()
    for i, line in enumerate(reversed(host)):
        cv.put(bottom - i, 1, line, "mute", sb - 2)


def status_line(app, cv) -> None:
    g = app.g
    y = cv.h - 2
    label, prog, started = app.jobs.state()
    if label:
        sp = g.spin[int(time.time() * 8) % len(g.spin)]
        x = cv.put(y, 1, f"{sp} {label}", "accent")
        x = cv.put(y, x, f"  {fmt_dur(time.time() - started)}", "mute")
        if prog:
            cv.put(y, x + 2, prog, "mute")
        return
    msg, style, at = app.jobs.toast
    if msg and time.time() - at < 6:
        s = {"bad": g.no, "warn": g.warn, "ok": g.ok}.get(style, g.dot)
        cv.put(y, 1, f"{s} {msg}", style if style != "text" else "text")


def footer(app, cv) -> None:
    y = cv.h - 1
    x = 1
    hints = app.hints()
    right = [("?", "help"), ("q", "quit")]
    room = cv.w - 16
    for k, d in hints:
        if x + len(k) + len(d) + 3 > room:
            break
        x = cv.put(y, x, k, "key")
        x = cv.put(y, x + 1, d, "mute") + 3
    x = cv.w - 15
    for k, d in right:
        x = cv.put(y, x, k, "key")
        x = cv.put(y, x + 1, d, "mute") + 2


# ------------------------------------------------------------------------------------------------------ helpers
def heading(cv, y, x, w, title, extra="", style="head") -> None:
    cv.put(y, x, title.upper(), style)
    if extra:
        cv.put(y, x + len(title) + 2, extra, "mute", w - len(title) - 2)


def empty_state(cv, top, bottom, x0, cw, title, lines) -> None:
    y = top + max(1, (bottom - top - len(lines) - 2) // 3)
    cv.put(y, x0 + 2, title, "head")
    for i, line in enumerate(lines):
        cv.segs(y + 2 + i, x0 + 2, line if isinstance(line, list) else [(line, "mute")], cw - 4)


def rows_list(app, cv, y, x, w, h, rows, sel, focused, scroll_key) -> None:
    """A selectable list: rows are [(text, style), ...] segment lists.  Keeps the selection in view."""
    if not rows:
        return
    off = app.scroll.get(scroll_key, 0)
    if sel < off:
        off = sel
    elif sel >= off + h:
        off = sel - h + 1
    off = max(0, min(off, max(0, len(rows) - h)))
    app.scroll[scroll_key] = off
    for i in range(h):
        j = off + i
        if j >= len(rows):
            break
        on = j == sel
        if on and focused:
            cv.fill(y + i, x, w, "sel")
            cv.put(y + i, x + 1, "".join(t for t, _ in rows[j]), "sel", w - 1)
        else:
            if on:
                cv.put(y + i, x, app.g.cur, "accent", 1)
            cv.segs(y + i, x + 1, [(t, "accent" if on and s == "text" else s) for t, s in rows[j]], w - 1)
    if len(rows) > h:
        cv.put(y + h - 1 if off + h < len(rows) else y, x + w - 1, app.g.more if off + h < len(rows) else "^", "mute")


def kv(cv, y, x, w, label, parts, lw=9) -> None:
    cv.put(y, x, label, "mute", lw)
    cv.segs(y, x + lw, parts if isinstance(parts, list) else [(parts, "text")], w - lw)


def gauge(app, cv, y, x, w, frac, style=None) -> int:
    full, empty = bar(frac, w, app.g)
    if style is None:
        style = "bad" if isinstance(frac, (int, float)) and frac > 0.95 else "accent"
    x = cv.put(y, x, full, style)
    return cv.put(y, x, empty, "bar_bg")


# ------------------------------------------------------------------------------------------------------ Running
def server_rows(app, snaps, mets) -> list:
    g, rows = app.g, []
    for sn in snaps:
        r = sn["running"]
        live = (mets.get(r["port"]) or {}).get("live") or {}
        state = live.get("state") or ("ready" if sn["ready"] else "loading")
        if not sn["ready"]:
            mark, st, word = g.spin[int(time.time() * 8) % len(g.spin)], "warn", "loading"
        elif sn["code"] == 401:
            mark, st, word = g.warn, "warn", "needs API key"
        else:
            busy = state not in ("idle", "ready")
            mark, st, word = g.on, "ok", (f"{state} {live.get('tok_s'):.0f} tok/s" if busy and
                                          isinstance(live.get("tok_s"), (int, float)) else state)
        where = "network" if r["host"] not in ("127.0.0.1", "localhost", "::1") else "local"
        cards = ", ".join(app.X.card_name(c) for c in r["cards"]) or "?"
        par = live.get("parallel")
        slots = f"  {live.get('running', 0)}/{par} busy" if par else ""
        name = [(label_of(app, app.model_by_id(r["id"]), r["id"])[0], "text")]     # its cards follow
        rows.append([(f"{mark} ", st), *name, (f"  {word}", st),
                     (f"  :{r['port']} {where}  {cards}  up {fmt_dur(time.time() - r['since'])}{slots}", "mute")])
    return rows


def layout_words(X, p) -> str:
    """A preset's layout in words: "layer split at 20", "a copy per card", "helper card (4000 MiB)"."""
    lay = p.get("layout") or "one"
    w = getattr(X, "LAYOUT_WORDS", {}).get(lay, lay)
    if lay == "split" and p.get("split_at"):
        w += f" at {p['split_at']}"
    if lay == "helper" and p.get("helper_mib"):
        w += f" ({p['helper_mib']} MiB)"
    return w


def label_of(app, m, fallback=""):
    """xeway's model_label with this terminal's dot (ASCII terminals get "-")."""
    label, tag = app.X.model_label(m, fallback)
    return label.replace(" · ", f" {app.g.dot} "), tag


def running(app, cv, top, bottom, x0, cw) -> None:
    g, lv = app.g, app.live_view
    snaps, mets = lv["snaps"], lv["metrics"]
    focused = app.focus == "main"
    y = top
    if not lv["loaded"]:
        cv.put(y + 1, x0, f"{g.spin[int(time.time() * 8) % len(g.spin)]} reading servers and cards", "mute")
        return
    heading(cv, y, x0, cw, "Servers", f"{len(snaps)}" if snaps else "")
    y += 1
    rt = lv.get("router") or {}
    if rt.get("on"):          # one address for every model (xeway router): its line, ✓ when it answers
        cv.segs(y, x0, [(f"{g.on if rt.get('running') else g.warn} ", "ok" if rt.get("running") else "warn"),
                        (rt.get("words", ""), "text"), ("   o", "key"), (" turns it off", "mute")], cw)
        y += 2
    if not snaps:
        cv.put(y, x0, f"{g.off} Nothing is running.", "text")
        cv.segs(y + 1, x0, [("  n", "key"), (" sets up a model;  ", "mute"), ("2", "key"), (" Presets or ", "mute"),
                            ("4", "key"), (" Installed start one.", "mute")], cw)
        y += 3
    else:
        rows = server_rows(app, snaps, mets)
        app.running_i = max(0, min(app.running_i, len(rows) - 1))
        n = min(len(rows), 4)
        rows_list(app, cv, y, x0, cw, n, rows, app.running_i, focused, "running")
        y += n + 1
        y = server_detail(app, cv, y, x0, cw, snaps[app.running_i], mets, bottom)
        y += 1
    xpu_panel(app, cv, y, x0, cw, bottom)


def server_detail(app, cv, y, x0, cw, sn, mets, bottom) -> int:
    g, X = app.g, app.X
    r, st = sn["running"], sn["st"] if isinstance(sn["st"], dict) else {}
    met = mets.get(r["port"]) or {}
    live, eng = met.get("live") or {}, met.get("engine") or {}
    lt = st.get("last_timings") or {}
    act = st.get("activity") or {}
    cc = met.get("conversation_cache") or {}
    lw = 10
    if y > bottom:
        return y
    m = next((x for x in app.live_view["models"] if x["id"] == r["id"]), None)
    kv(cv, y, x0, cw, "Model", [(label_of(app, m, r["id"])[0], "text"),
                                 (f"  {X.fmt_ctx(eng['context'])} context" if isinstance(eng.get("context"), int)
                                  else "", "mute"),
                                 (f" x {live.get('parallel')}" if live.get("parallel") else "", "mute"),
                                 (f"  KV {eng.get('kv')}" if eng.get("kv") else "", "mute"),
                                 (f"  {eng.get('version')}" if eng.get("version") else "", "mute")], lw)
    y += 1
    tok = app.live.series("tok", r["id"])
    state = live.get("state") or "idle"
    now = [(state, "ok" if state != "idle" else "text")]
    if isinstance(live.get("tok_s"), (int, float)) and state != "idle":
        now.append((f"  {live['tok_s']:.1f} tok/s", "accent"))
    if live.get("queued"):
        now.append((f"  {live['queued']} queued", "warn"))
    sl = spark(tok, 24, g)
    if sl.strip():
        now.append(("  " + sl, "accent"))
    if y <= bottom:
        kv(cv, y, x0, cw, "Now", now, lw)
        y += 1
    slots = live.get("slots") or []
    if slots and y <= bottom:
        parts = []
        for s in slots[:8]:
            held = s.get("held_tokens") or 0
            parts += [(f"[{s.get('slot')} ", "mute"), (s.get("state", "?"), "ok" if s.get("state") != "idle"
                                                       else "text"),
                      (f" {held / 1000:.1f}K" if held >= 1000 else f" {held}", "mute"), ("]  ", "mute")]
        kv(cv, y, x0, cw, "Slots", parts, lw)
        y += 1
    if lt and y <= bottom:
        pp, dg = lt.get("prompt_per_second"), lt.get("predicted_per_second")
        parts = []
        if isinstance(pp, (int, float)):
            parts.append((f"read {lt.get('prompt_n')} tok at {pp:.0f} tok/s", "text"))
        if isinstance(dg, (int, float)):
            parts.append((f"  wrote {lt.get('predicted_n')} at {dg:.1f} tok/s", "text"))
        if lt.get("draft_n"):
            parts.append((f"  drafts {lt.get('draft_n_accepted', 0)}/{lt['draft_n']} kept "
                          f"({100 * lt.get('draft_n_accepted', 0) / lt['draft_n']:.0f}%)", "mute"))
        kv(cv, y, x0, cw, "Last", parts or [("no request yet", "mute")], lw)
        y += 1
    if y <= bottom:
        parts = [(f"{act.get('requests', 0)} requests", "text")]
        if act.get("in_flight"):
            parts.append((f", {act['in_flight']} in flight", "ok"))
        if isinstance(act.get("last_request_at"), (int, float)):
            parts.append((f", last {fmt_dur(time.time() - act['last_request_at'])} ago", "mute"))
        if cc.get("prompt_tokens"):
            parts.append((f"  cache reused {100 * cc.get('reused_tokens', 0) / cc['prompt_tokens']:.0f}% of prompt "
                          "tokens", "mute"))
        kv(cv, y, x0, cw, "Totals", parts, lw)
        y += 1
    if y <= bottom:
        cfg = (m or {}).get("cfg") or {}
        # the server sends these as {"enabled": ..., "available": ...}: a dict is truthy even when it says no
        ig, sv = st.get("image_generation"), st.get("vision")
        img = (ig.get("enabled") is True) if isinstance(ig, dict) else (bool(ig) or bool(cfg.get("images")))
        vis = (sv.get("available") is True) if isinstance(sv, dict) else bool(sv)
        parts = [(f"{g.ok if vis else g.dash} vision", "ok" if vis else "mute"),
                 (f"  {g.ok if img else g.dash} images", "ok" if img else "mute"),
                 (f"  {g.ok if cfg.get('api_key') else g.dash} API key", "ok" if cfg.get("api_key") else "mute"),
                 (f"  log {r['log']}" if r.get("log") else "", "mute")]
        kv(cv, y, x0, cw, "Has", parts, lw)
        y += 1
    return y


def xpu_panel(app, cv, y, x0, cw, bottom) -> None:
    g, lv = app.g, app.live_view
    cards = lv["cards"]
    if y > bottom:
        return
    heading(cv, y, x0, cw, "XPUs", f"from {lv['source']}" if lv["source"] else "")
    y += 1
    if not cards:
        cv.put(y, x0, f"{g.warn} No Intel card found (xpumd, sysfs and xpu-smi gave nothing).", "warn")
        return
    by = {}
    for sn in lv["snaps"]:
        for c in sn["running"]["cards"]:
            rid = sn["running"]["id"]
            by.setdefault(c, []).append(label_of(app, app.model_by_id(rid), rid)[0])
    bw = max(8, min(20, cw // 6))
    sw = max(8, min(30, cw - bw - 40))
    if bottom - y + 1 < len(cards) * 5 + 1:          # short screen: two lines a card
        for c in cards:
            if y + 1 > bottom:
                return
            pci = c.get("pci", "?")
            cv.segs(y, x0, [(f"xe{c.get('idx', '?')}", "accent"), (f"  {c.get('name', '')}", "text"),
                            (f"  {c.get('link_short', '')}", "warn" if c.get("link_below") else "mute"),
                            (f"  {', '.join(by.get(pci, [])) or 'free'}", "mute")], cw)
            busy, mt, mu = c.get("busy"), c.get("mem_total"), c.get("mem_used")
            p, t = c.get("power"), c.get("temp")
            x = cv.put(y + 1, x0 + 2, "Load ", "mute")
            x = gauge(app, cv, y + 1, x, 8, busy / 100 if isinstance(busy, (int, float)) else None)
            x = cv.put(y + 1, x + 1, f"{busy:3.0f}%" if isinstance(busy, (int, float)) else "  ?", "text")
            x = cv.put(y + 1, x + 2, "VRAM ", "mute")
            x = gauge(app, cv, y + 1, x, 8, mu / mt if isinstance(mu, (int, float)) and mt else None)
            x = cv.put(y + 1, x + 1, f"{mu / 2 ** 30:.1f}/{mt / 2 ** 30:.0f} GiB" if isinstance(mu, (int, float))
                       and mt else "?", "text")
            cv.put(y + 1, x + 2, (f"{p:.0f} W  " if isinstance(p, (int, float)) else "") +
                   (f"{t:.0f}{g.deg}C" if isinstance(t, (int, float)) else ""),
                   "warn" if isinstance(t, (int, float)) and t >= 90 else "mute")
            y += 2
        ram = app.ram()
        if ram and y <= bottom:
            cv.put(y, x0, "RAM", "accent")
            gauge(app, cv, y, x0 + 8, bw, ram[1] and ram[0] / ram[1])
            cv.put(y, x0 + 9 + bw, f"{ram[0]:.0f} / {ram[1]:.0f} GiB", "text")
        return
    for c in cards:
        if y > bottom:
            return
        pci = c.get("pci", "?")
        cv.segs(y, x0, [(f"xe{c.get('idx', '?')}", "accent"), (f"  {c.get('name', '')}", "text"),
                        (f"  {pci}", "mute"), (f"  {c.get('link_short', '')}", "warn" if c.get("link_below") else "mute"),
                        (f"  {', '.join(by.get(pci, [])) or 'free'}", "text" if by.get(pci) else "mute")], cw)
        y += 1
        rows = []
        busy = c.get("busy")
        rows.append(("Load", busy / 100 if isinstance(busy, (int, float)) else None,
                     f"{busy:5.1f}%" if isinstance(busy, (int, float)) else "    ?",
                     spark(app.live.series("busy", pci), sw, g, 100)))
        mt, mu = c.get("mem_total"), c.get("mem_used")
        rows.append(("VRAM", mu / mt if isinstance(mu, (int, float)) and mt else None,
                     f"{mu / 2 ** 30:.1f} / {mt / 2 ** 30:.1f} GiB" if isinstance(mu, (int, float)) and mt else "?",
                     ""))
        p = c.get("power")
        lim = 275.0
        rows.append(("Power", p / lim if isinstance(p, (int, float)) else None,
                     f"{p:5.0f} W" if isinstance(p, (int, float)) else "    ?",
                     spark(app.live.series("power", pci), sw, g, lim)))
        for label, frac, val, sp in rows:
            if y > bottom:
                return
            cv.put(y, x0 + 2, label, "mute")
            gauge(app, cv, y, x0 + 8, bw, frac)
            x = cv.put(y, x0 + 9 + bw, val, "text")
            if sp:
                cv.put(y, max(x + 2, x0 + 9 + bw + 18), sp, "accent")
            if label == "Load":
                t, mtp = c.get("temp"), c.get("mem_temp")
                hot = isinstance(t, (int, float)) and t >= 90
                tx = (f"{t:.0f}{g.deg}C" if isinstance(t, (int, float)) else "?") + \
                     (f" (memory {mtp:.0f}{g.deg}C)" if isinstance(mtp, (int, float)) else "")
                cv.put(y, x0 + cw - len(tx) - 6, ("! " if hot else "") + tx, "warn" if hot else "mute")
            if label == "VRAM":
                f, fm = c.get("freq"), c.get("freq_max")
                if isinstance(f, (int, float)):
                    tx = f"{f:.0f}" + (f" / {fm:.0f} MHz" if isinstance(fm, (int, float)) else " MHz")
                    cv.put(y, x0 + cw - len(tx) - 6, tx, "mute")
            if label == "Power":
                eng = [n for n in ("compute", "copy", "media", "render") if isinstance(c.get(n), (int, float))]
                tx = "  ".join(f"{n} {c[n]:.0f}%" for n in eng[:2])
                if tx and x0 + 9 + bw + 18 + sw + 2 + len(tx) < x0 + cw:
                    cv.put(y, x0 + cw - len(tx) - 6, tx, "mute")
            y += 1
        y += 1
    ram = app.ram()
    if ram and y <= bottom:
        used, total = ram
        cv.put(y, x0, "RAM", "accent")
        gauge(app, cv, y, x0 + 8, bw, used / total if total else None)
        cv.put(y, x0 + 9 + bw, f"{used:.0f} / {total:.0f} GiB", "text")


# ------------------------------------------------------------------------------------------------------ Presets
def presets(app, cv, top, bottom, x0, cw) -> None:
    g, lv, X = app.g, app.live_view, app.X
    ps = lv["presets"]
    if not ps:
        empty_state(cv, top, bottom, x0, cw, "No presets yet", [
            "A preset remembers a model and how to run it: context, cards, vision, port and access.",
            "", [("n", "key"), ("  start a setup; its last step saves a preset", "mute")],
            [("4", "key"), ("  Installed: ", "mute"), ("p", "key"), (" saves an installed model as a preset", "mute")]])
        return
    running_ids = {sn["running"]["id"] for sn in lv["snaps"]}
    rows = []
    for p in ps:
        if p.get("error"):
            rows.append([(f"{g.no} ", "bad"), (p["name"], "text"), (f"  cannot be read: {p['error']}", "bad")])
            continue
        on = p.get("model") in running_ids
        have = any(m["id"] == p.get("model") and not m.get("error") for m in lv["models"])
        mark, st = (g.on, "ok") if on else (g.off, "mute") if have else (g.warn, "warn")
        rows.append([(f"{mark} ", st), (f"{p['name']:<20}", "text"),
                     (f"  {X.fmt_ctx(int(p.get('context') or 4096))} x {p.get('concurrency') or 1}", "mute"),
                     (f"  {layout_words(X, p)}" if p.get("layout") not in (None, "one") else "", "mute"),
                     (f"  {'network' if p.get('network') else 'local'} :{p.get('port', X.DEFAULT_PORT)}", "mute"),
                     ("  " + " ".join(x for x in label_of(app, app.model_by_id(p.get("model")), p.get("model", "?"))
                                      if x),
                      "mute" if have else "warn")])
    app.presets_i = max(0, min(app.presets_i, len(rows) - 1))
    heading(cv, top, x0, cw, "Presets", f"{len(ps)}")
    split = top + 1 + max(3, min(len(rows), (bottom - top) // 2))
    rows_list(app, cv, top + 1, x0, cw, split - top - 1, rows, app.presets_i, app.focus == "main", "presets")
    cv.hline(split, x0, cw)
    p = ps[app.presets_i]
    y = split + 1
    if p.get("error"):
        cv.put(y, x0, f"{g.no} presets/{p['name']}.json cannot be read: {p['error']}", "bad")
        return
    m = next((x for x in lv["models"] if x["id"] == p.get("model")), None)
    kv(cv, y, x0, cw, "Model", [(label_of(app, m, p.get("model", "?"))[0], "text"),
                                 ("" if m else f"  {g.warn} not installed", "warn")])
    kv(cv, y + 1, x0, cw, "Runs", f"{X.fmt_ctx(int(p.get('context') or 4096))} context x {p.get('concurrency') or 1} "
       f"chat{'s' if (p.get('concurrency') or 1) != 1 else ''}" +
       (f"{' on each card' if p['layout'] == 'replicas' else ''}, {layout_words(X, p)}"
        if p.get("layout") not in (None, "one") else
        " on " + (X.card_name(p["card"]) if p.get("gpus") == 1 and p.get("card") else "1 card" if p.get("gpus") == 1
                  else f"{p.get('gpus') or 'all'} cards")))
    kv(cv, y + 2, x0, cw, "Access", [(f"{'network (0.0.0.0)' if p.get('network') else 'this machine only'}", "text"),
                                      (f"  port {p.get('port', X.DEFAULT_PORT)}", "text"),
                                      (f"  {g.ok} API key" if p.get("api_key") else f"  {g.dash} no API key",
                                       "ok" if p.get("api_key") else "mute")])
    kv(cv, y + 3, x0, cw, "Vision", p.get("vision") or "off")
    extra = [x for x in (f"KV {p['kv']}" if p.get("kv") else "", "shared pass" if p.get("shared") else "",
                         "n-gram table in RAM" if p.get("ple") == "ram" else "",
                         p.get("extra_args") or "",
                         f"aliases {', '.join(p['aliases'])}" if p.get("aliases") else "") if x]
    if extra:
        kv(cv, y + 4, x0, cw, "Also", "  ".join(extra))
    if p.get("saved"):
        kv(cv, y + 5, x0, cw, "Saved", [(p["saved"], "mute")])


# ------------------------------------------------------------------------------------------------------ Models
def models(app, cv, top, bottom, x0, cw) -> None:
    g, X, cat = app.g, app.X, app.cat
    groups = cat.groups()
    detail_h = 8
    ch = bottom - top - detail_h - 1
    w1 = max(14, min(24, cw // 4))
    w2 = max(18, min(34, cw // 3))
    w3 = cw - w1 - w2 - 4
    xs = [x0, x0 + w1 + 2, x0 + w1 + w2 + 4]
    ws = [w1, w2, w3]
    col = app.mcol if app.focus == "main" else -1
    titles = ["Families", "Models", "Quants"]
    for i in range(3):
        cv.put(top, xs[i], titles[i].upper(), "head" if col == i else "mute", ws[i])
    for i in (1, 2):
        cv.vline(top, xs[i] - 1, ch + 1)
    # families
    inst = app.installed_by_group()
    rows = [[(t, "text"), (f"  {inst[gk]}" if inst.get(gk) else "", "ok")] for gk, t, _ in groups]
    app.gi = max(0, min(app.gi, len(rows) - 1))
    rows_list(app, cv, top + 1, xs[0], ws[0], ch, rows, app.gi, col == 0, "m0")
    gk = groups[app.gi][0]
    vs = cat.models(gk)
    rows = []
    for v in vs:
        mark = sum(1 for m in app.live_view["models"] if not m.get("error") and
                   (X.family_of(m) or {}).get("family") == v["family"])
        rows.append([(model_name(v), "text"), (f"  {g.on}" if mark else "", "ok")])
    app.vi = max(0, min(app.vi, len(rows) - 1))
    rows_list(app, cv, top + 1, xs[1], ws[1], ch, rows, app.vi, col == 1, "m1")
    e = vs[app.vi] if vs else None
    q = cat.quants(e) if e else None
    sizes = (q or {}).get("sizes") or []
    if e is not None and q is not None:
        if q["state"] == "loading" and not sizes:
            cv.put(top + 1, xs[2], f"{g.spin[int(time.time() * 8) % len(g.spin)]} asking Hugging Face", "mute", ws[2])
        elif q["state"] == "error" and not sizes:
            cv.put(top + 1, xs[2], f"{g.no} {q['err']}", "bad", ws[2])
            cv.segs(top + 2, xs[2], [("r", "key"), (" tries again", "mute")], ws[2])
        else:
            rows = []
            for t in sizes:
                ft = app.fit_of(e, t)
                inst_ = t.get("config") or t.get("installed")
                lab = max(8, min(14, ws[2] - 26))
                rows.append([(f"{sym(g, ft['sym'])} ", ft["style"]), (f"{clip(t['label'], lab):<{lab}}", "text"),
                             (f"{t['download'] / 1e9:5.0f} GB", "mute"),
                             (f" {g.on}" if inst_ else "  ", "ok" if t.get("config") else "warn"),
                             (f" {ft['short']}", ft["style"])])
            app.ti = max(0, min(app.ti, len(rows) - 1))
            rows_list(app, cv, top + 1, xs[2], ws[2], ch, rows, app.ti, col == 2, "m2")
    cv.hline(top + ch + 1, x0, cw)
    model_detail(app, cv, top + ch + 2, bottom, x0, cw, groups[app.gi], e,
                 sizes[app.ti] if sizes and app.mcol == 2 and app.ti < len(sizes) else None)


def model_name(v: dict) -> str:
    """A model's short name in the catalog: its maker's name for it."""
    t = v["title"]
    for cut in ("Qwen3.8-Flash-Next ", "Qwen 3.8 Flash-Next ", "Qwen4-35B-A3B ", "Qwen3.6-35B-A3B "):
        if t.startswith(cut) and len(t) > len(cut) + 2:
            t = t[len(cut):]
    return t.strip("() ") if t.startswith("(") else t


def feature_parts(app, e) -> list:
    g, out = app.g, []
    for name, yes in M.features(app.X, e):
        out.append((f"{g.ok if yes else g.dash} {name}   ", "ok" if yes else "mute"))
    if e.get("license"):
        out.append((e["license"], "mute"))
    return out


def model_detail(app, cv, y, bottom, x0, cw, grp, e, t) -> None:
    g, X = app.g, app.X
    if app.mcol == 0 or e is None:
        cv.put(y, x0, grp[1], "head")
        for i, line in enumerate(wrap(grp[2][0].upper() + grp[2][1:] + ".", cw)[:3]):
            cv.put(y + 1 + i, x0, line, "text")
        n = len(app.cat.models(grp[0]))
        cv.put(y + 5, x0, f"{n} model{'s' if n != 1 else ''} in this family", "mute")
        return
    if t is None:
        cv.segs(y, x0, [(e["title"], "head"), (f"   {e.get('by', '')}", "mute")], cw)
        lines = wrap(e.get("about", ""), cw)[:3]
        for i, line in enumerate(lines):
            cv.put(y + 1 + i, x0, line, "text")
        cv.segs(y + 5, x0, feature_parts(app, e), cw)
        cv.put(y + 6, x0, f"huggingface.co/{e['repo']}   max context {X.fmt_ctx(e['max_ctx'])}", "mute")
        return
    ft = app.fit_of(e, t)
    state, sst = M.installed_state(t)
    cv.segs(y, x0, [(t["label"], "head"), (f"   {model_name(e)}", "text"), (f"   {t.get('about', '')}", "mute")], cw)
    cv.segs(y + 1, x0, [("Download ", "mute"), (f"{t['download'] / 1e9:.1f} GB", "text"),
                        ("   in memory ", "mute"), (fmt_bytes(t.get("resident")), "text"),
                        ("   ", "mute"), (f"{g.on if t.get('config') else g.off} {state}", sst)], cw)
    cv.segs(y + 2, x0, [(f"{sym(g, ft['sym'])} ", ft["style"]), (ft["words"], ft["style"] if ft["style"] != "ok"
                                                                  else "text")], cw)
    cv.put(y + 3, x0, app.host_line(), "mute", cw)
    cv.segs(y + 5, x0, feature_parts(app, e), cw)
    if t.get("config"):
        cv.put(y + 6, x0, f"configs/{t['config']}.json", "mute", cw)
    elif not t.get("known"):
        cv.put(y + 6, x0, f"{g.warn} not in the engine's tested list: it may need settings of its own", "warn", cw)


# ------------------------------------------------------------------------------------------------------ Installed
def installed(app, cv, top, bottom, x0, cw) -> None:
    """One row a downloaded model (and quant); its other layouts are run through Presets."""
    g, lv, X = app.g, app.live_view, app.X
    groups = app.installed_groups()
    if not groups:
        empty_state(cv, top, bottom, x0, cw, "No models installed", [
            "Models are downloaded and set up from the catalog.",
            "", [("3", "key"), ("  Models: pick a family, a model and a quant, then ", "mute"), ("i", "key"),
                 (" installs it", "mute")],
            [("n", "key"), ("  the setup walks through it and starts it", "mute")]])
        return
    running_ids = {sn["running"]["id"] for sn in lv["snaps"]}
    rows = []
    for gr in groups:
        m = gr["base"]
        if m.get("error"):
            rows.append([(f"{g.no} ", "bad"), (m["id"], "text"), ("  cannot be read", "bad")])
            continue
        on = bool(gr["ids"] & running_ids)
        upd = hasattr(X, "update_of") and any(X.update_of(i) for i in gr["ids"] | {m["id"]})
        rows.append([(f"{g.on if on else g.off} ", "ok" if on else "mute"), (label_of(app, m)[0], "text")] +
                    ([("  update", "warn")] if upd else []))
    app.installed_i = max(0, min(app.installed_i, len(rows) - 1))
    heading(cv, top, x0, cw, "Installed", f"{len(groups)}")
    split = top + 1 + max(3, min(len(rows), (bottom - top) // 2))
    rows_list(app, cv, top + 1, x0, cw, split - top - 1, rows, app.installed_i, app.focus == "main", "installed")
    cv.hline(split, x0, cw)
    gr = groups[app.installed_i]
    m = gr["base"]
    y = split + 1
    if m.get("error"):
        cv.put(y, x0, f"{g.no} configs/{m['id']}.json: {m['error']}", "bad", cw)
        return
    cfg = m["cfg"]
    fam = X.family_of(m)
    live = sorted(gr["ids"] & running_ids)
    kv(cv, y, x0, cw, "Model", [(label_of(app, m)[0], "text"),
                                ("" if fam else "  (not in the catalog)", "mute"),
                                (f"   {g.on} running" if live else f"   {g.off} stopped", "ok" if live else "mute"),
                                (f" as {label_of(app, app.model_by_id(live[0]))[1]}" if live and live[0] != m["id"]
                                 and label_of(app, app.model_by_id(live[0]))[1] else "", "mute")])
    kv(cv, y + 1, x0, cw, "Runs", f"{X.fmt_ctx(X.ctx_of(cfg))} context x {X.par_of(cfg)} "
       f"chat{'s' if X.par_of(cfg) != 1 else ''} on "
       f"{X.cards_words(X.cards_of(cfg))}" + (f"   KV {X.arg_of(cfg, '--kv')}" if X.arg_of(cfg, "--kv") else "") +
       ("   n-gram table in RAM" if hasattr(X, "ple_mode") and X.ple_mode(cfg) == "ram" else ""))
    kv(cv, y + 2, x0, cw, "Access", [(f"{'network (0.0.0.0)' if X.network_of(cfg) else 'this machine only'}", "text"),
                                      (f"  port {X.port_of(cfg)}", "text"),
                                      (f"  {g.ok} API key" if cfg.get("api_key") else f"  {g.dash} no API key",
                                       "ok" if cfg.get("api_key") else "mute")])
    vm = X.vision_mode(cfg)
    kv(cv, y + 3, x0, cw, "Has", [(f"{g.ok if vm != 'off' else g.dash} {vm if vm != 'off' else 'no'} vision",
                                   "ok" if vm != "off" else "mute"),
                                  (f"   {g.ok if cfg.get('images') else g.dash} image gen",
                                   "ok" if cfg.get("images") else "mute")])
    names = [p["name"] for p in lv["presets"] if not p.get("error") and p.get("model") in gr["ids"]]
    kv(cv, y + 4, x0, cw, "Presets", [(", ".join(names), "text")] if names else
       [("none yet  ", "mute"), ("p", "key"), (" saves these settings as one", "mute")])
    if hasattr(X, "known_updates"):             # the last check of the Hub (xeway updates; c checks again)
        ku = X.known_updates()
        u = next((X.update_of(i) for i in sorted(gr["ids"] | {m["id"]}) if X.update_of(i)), None)
        mine = next((s for s in ku.get("sizes") or [] if s.get("config") in gr["ids"] | {m["id"]}), None)
        ago = f" {X.fmt_dur(time.time() - ku['checked'])} ago" if ku.get("checked") else ""
        if u:
            line = [(f"{g.warn} newer files on the Hub: ", "warn"), (X.update_words(u).split(": ", 1)[-1], "text"),
                    ("  ", "mute"), ("u", "key"), (" updates", "mute")]
        elif mine and mine.get("state") == "current":
            line = [(f"{g.ok} the same files as the Hub's (checked{ago})  ", "ok"), ("c", "key"),
                    (" checks again", "mute")]
        else:
            line = [("not checked" if not ku else "cannot tell", "mute"), ("  ", "mute"), ("c", "key"),
                    (" checks the Hub", "mute")]
        kv(cv, y + 5, x0, cw, "Hub", line)


# ------------------------------------------------------------------------------------------------------ Log
def log(app, cv, top, bottom, x0, cw) -> None:
    srcs = app.log_sources()
    app.log_i = max(0, min(app.log_i, len(srcs) - 1))
    x = x0
    for i, (name, _p) in enumerate(srcs):
        st = "sel" if i == app.log_i and app.focus == "main" else "accent" if i == app.log_i else "mute"
        x = cv.put(top, x, f" {name} ", st) + 1
        if x > x0 + cw - 10:
            break
    lines = app.log_lines(srcs[app.log_i])
    h = bottom - top - 1
    if not lines:
        cv.put(top + 2, x0, "Nothing here yet." if app.log_i == 0 else "This log is empty.", "mute")
        return
    end = max(0, len(lines) - app.log_scroll)
    start = max(0, end - h)
    for i, line in enumerate(lines[start:end]):
        st = "bad" if line.lstrip().startswith(("!", "error", "Error", "ERROR", "Traceback")) else \
            "warn" if "warning" in line.lower()[:40] else "text"
        cv.put(top + 2 + i, x0, line, st, cw)
    if app.log_scroll:
        cv.put(bottom, x0 + cw - 24, f" {app.log_scroll} lines up · G end ", "warn")


# ------------------------------------------------------------------------------------------------------ wizard
# ------------------------------------------------------------------------------------------------------ Bench
def bench(app, cv, top, bottom, x0, cw) -> None:
    g, b = app.g, app.bench
    try:
        B = app.bench_mod()
    except Exception as ex:                       # xeway_bench.py missing beside xeway
        empty_state(cv, top, bottom, x0, cw, "The benchmark is not available", [str(ex)])
        return
    m = app.bench_model()
    if m is None:
        empty_state(cv, top, bottom, x0, cw, "No model to benchmark", ["Install one first: 3 Models."])
        return
    focused = app.focus == "main"
    on = {sn["running"]["id"] for sn in app.live_view["snaps"]}
    tg = app.bench_toggle()
    heading(cv, top, x0, cw, "Benchmark", "how fast a model runs here; compare one setting")
    test_key, test_title, test_about = B.TESTS[b["test"]]
    cells = [
        [(label_of(app, m, m["id"])[0], "text"), ("  running" if m["id"] in on else "  not running: started for it",
                                                  "ok" if m["id"] in on else "mute")],
        [(test_title, "text"), (f"  {test_about}", "mute")],
        [(", ".join(map(str, B.AT_ONCE[b["at"]])), "text"), ("  requests at once", "mute")],
        [(str(b["rounds"]), "text"), ("  round" + ("s" if b["rounds"] > 1 else "") + " of each", "mute")],
        [(f"{tg['title']}" if tg else "nothing", "text"),
         (f"  now {B.value_words(tg['key'], tg['current'], app.X)}" if tg and not tg.get("text") else
          "  measure it as it is" if not tg else "", "mute")],
    ]
    if tg is None:
        cells.append([("", "mute")])
    elif tg.get("text"):
        cells.append([(b["flags"] or "(press Enter to type flags)", "text" if b["flags"] else "mute")])
    else:
        parts = []
        for i, v in enumerate(tg["values"]):
            cur = v == tg["current"]
            picked = cur or repr(v) in b["values"]
            word = B.value_words(tg["key"], v, app.X)
            st = "accent" if (b["row"] == app.BENCH_VALUES and focused and i == b["vi"]) else "ok" if picked else "mute"
            parts.append(((f"[{g.ok if picked else ' '}] " + word + ("*" if cur else "")), st))
            parts.append(("  ", "mute"))
        cells.append(parts)
    active = app.bench_active()
    plan = app.bench_plan()
    cells.append([(" Start " if not active else " Running... ", "sel" if b["row"] == app.BENCH_START and focused
                   else "accent"), (f"  {plan}" if not active else "  one run at a time", "mute")])
    y = top + 1
    for i, (label, parts) in enumerate(zip(app.BENCH_ROWS, cells)):
        sel = b["row"] == i and focused
        if sel:
            cv.put(y + i, x0, g.cur, "accent", 1)
        if i == app.BENCH_VALUES and tg is None:
            continue
        cv.put(y + i, x0 + 2, label, "accent" if sel else "mute", 9)
        cv.segs(y + i, x0 + 11, parts, cw - 12)
    y += len(cells)
    if tg is not None and tg.get("note"):
        cv.put(y, x0 + 11, tg["note"], "mute", cw - 12)
    y += 1
    cv.hline(y, x0, cw)
    js = app.bench_jobs()
    if not js:
        cv.put(y + 1, x0 + 2, "No results yet: pick a test and Start. Results are kept in "
               "~/.local/state/xeway/bench and show on the web page /bench too.", "mute", cw - 4)
        return
    rows = []
    for j in js:
        sp = j.get("spec") or {}
        best = max((r.get("tok_s") or 0 for r in B.table_rows(j)), default=0)
        st = j.get("status")
        mark, sty = {"done": (g.ok, "ok"), "failed": (g.no, "bad"), "stopped": (g.warn, "warn")}.get(st, (g.on, "accent"))
        rows.append([(f"{mark} ", sty), (f"{(j.get('created') or '')[5:16]:<12}", "mute"),
                     (f"{dict((k, t) for k, t, _ in B.TESTS).get(sp.get('test'), '?'):<13}", "text"),
                     (f"{len(sp.get('variants') or [])} setting{'s' if len(sp.get('variants') or []) != 1 else ''}  ",
                      "mute"),
                     (f"best {best:.1f} tok/s  " if best else f"{st}  ", "text"),
                     (j.get("model_label") or sp.get("model", ""), "mute")])
    list_h = max(2, min(len(rows), (bottom - y) // 3))
    sel_i = b["row"] - app.BENCH_START - 1
    rows_list(app, cv, y + 1, x0, cw, list_h, rows, max(0, sel_i) if sel_i >= 0 else -1,
              focused and sel_i >= 0, "bench")
    y += list_h + 1
    cv.hline(y, x0, cw)
    j = js[sel_i] if 0 <= sel_i < len(js) else active or js[0]
    bench_detail(app, cv, y + 1, bottom, x0, cw, B, j)


def bench_detail(app, cv, y, bottom, x0, cw, B, j) -> None:
    g = app.g
    pr = j.get("progress") or {}
    busy = j.get("status") in ("starting", "running", "stopping")
    cv.segs(y, x0, [(j["id"], "text"), (f"  {j.get('status')}", "accent" if busy else "mute"),
                    (f"  {j.get('phase', '')}", "mute")], cw)
    y += 1
    if busy and pr:
        frac = pr["done"] / pr["total"] if pr.get("total") else 0
        x = gauge(app, cv, y, x0, min(30, cw // 3), frac)
        cv.put(y, x + 1, f"{pr['done']} of {pr['total']} requests ({pr['at_once']} at once)", "mute")
        y += 1
    rows = B.table_rows(j)
    if not rows:
        cv.put(y, x0, "no figures yet", "mute")
        return
    vw = max(10, min(30, max(len(r["variant"]) for r in rows)))
    cols = [("at once", 7), ("tok/s", 7), ("a chat", 7), ("TTFT s", 7), ("prompt", 7), ("drafts", 7), ("right", 6),
            ("change", 7)]
    hdr = f"{'setting':<{vw}} " + "".join(f"{h:>{w}}" for h, w in cols)
    cv.put(y, x0, hdr, "mute", cw)
    y += 1
    top_tok = max((r.get("tok_s") or 0 for r in rows), default=0) or 1
    for r in rows:
        if y > bottom:
            break
        if r.get("error"):
            cv.segs(y, x0, [(f"{r['variant'][:vw]:<{vw}} ", "text"), (r["error"], "bad")], cw)
            y += 1
            continue
        def f(v, fmt="{:.1f}"):
            return fmt.format(v) if isinstance(v, (int, float)) else "-" if v is None else str(v)
        d = r.get("delta")
        parts = [(f"{r['variant'][:vw]:<{vw}} ", "text"), (f"{r['at_once']:>7}", "text"),
                 (f"{f(r.get('tok_s')):>7}", "accent" if r.get("tok_s") == top_tok else "text"),
                 (f"{f(r.get('decode')):>7}", "text"), (f"{f(r.get('ttft'), '{:.2f}'):>7}", "text"),
                 (f"{f(r.get('prompt_tok_s'), '{:.0f}'):>7}", "text"),
                 (f"{(str(r['drafts']) + '%') if r.get('drafts') is not None else '-':>7}", "text"),
                 (f"{r.get('right') or '-':>6}", "text"),
                 (f"{('%+.1f%%' % d) if d is not None else '':>7}", "ok" if (d or 0) > 0 else "bad" if (d or 0) < 0
                  else "mute")]
        cv.segs(y, x0, parts, cw)
        y += 1
    env = j.get("env") or {}
    if y <= bottom and env:
        cards = sorted({c.get("name") or "?" for c in env.get("cards") or []})
        cv.put(y, x0, f"kernel {env.get('kernel', '?')}, {len(env.get('cards') or [])} x {', '.join(cards)}"
               f", XeWay {env.get('xeway', '')}", "mute", cw)


def wizard_steps(app, cv, top, bottom, sb) -> None:
    g, wz = app.g, app.wizard
    cv.put(top, 1, "SETUP", "head")
    roomy = bottom - top >= 2 * len(M.STEPS) + 1
    y = top + 2
    shown = 0
    for i, step in enumerate(M.STEPS):
        skip = wz.skipped(step)
        title = M.STEP_TITLE[step]
        if i == wz.step:
            cv.fill(y, 0, sb, "sel")
            cv.put(y, 1, f"{g.cur} {title}", "sel", sb - 1)
        elif skip:
            cv.put(y, 1, f"{g.dash} {title}", "mute", sb - 1)
        elif i < wz.step:
            cv.put(y, 1, g.ok, "ok")
            cv.put(y, 3, title, "text", sb - 3)
        else:
            cv.put(y, 1, f"{g.off} {title}", "mute", sb - 1)
        y += 1
        if roomy:
            s = "n/a" if skip else wz.summary(step) if i < wz.step else ""
            if s:
                cv.put(y, 3, s, "mute", sb - 4)
            y += 1
        shown += 1


def split_words(g, f, n) -> str:
    """The split row's value: two cards "‹ 20 ›  of 40: layers 0-19 on the first card"; more cards the first layer
    of each later card, "16,32  of 48: 0-15 | 16-31 | 32-47" (Enter types them; empty shares them evenly)."""
    k = f["gpus"]
    if k <= 2:
        at = f["split_at"]
        at = int(at) if str(at or "").isdigit() else None
        out = f"{g.left} {at or 'half'} {g.right}"
        if n:
            out += f"  of {n}: layers 0-{(at or n // 2) - 1} on the first card"
        return out
    pts = [int(x) for x in str(f["split_at"] or "").split(",") if x.strip().isdigit()]
    if len(pts) != k - 1 and n:
        pts = [round(n * i / k) for i in range(1, k)]
        shown = "even"
    else:
        shown = ",".join(map(str, pts)) or "even"
    if not n or len(pts) != k - 1:
        return shown
    edges = [0] + pts + [n]
    return f"{shown}  of {n}: " + " | ".join(f"{a}-{b - 1}" for a, b in zip(edges, edges[1:]))


def wiz_rows(app, wz) -> list[dict]:
    """The current step's rows: {"key", "label", "value", "style", "kind", "help"}.  kind: choice (Enter takes it),
    cycle (←→ change), toggle, text (Enter types), action (Enter does it), info (shown, not selectable)."""
    g, X, f = app.g, app.X, wz.f
    step = wz.name
    rows: list[dict] = []
    cont = {"key": "next", "label": f"Continue {g.right}", "value": "", "style": "accent", "kind": "action",
            "help": "On to the next step (Esc goes back)."}
    if step == "family":
        inst = app.installed_by_group()
        for i, (gk, t, note) in enumerate(app.cat.groups()):
            rows.append({"key": ("group", i), "label": t, "value": note + (f"  {g.on} {inst[gk]} here" if inst.get(gk)
                                                                            else ""),
                         "style": "mute", "kind": "choice", "help": "Enter takes this family and lists its models."})
    elif step == "model":
        group = app.cat.groups()[wz.gi][0]
        for i, v in enumerate(app.cat.models(group)):
            feats = " ".join(n for n, yes in M.features(X, v)[:3] if yes)
            rows.append({"key": ("variant", i), "label": model_name(v), "value": feats.lower() or "text only",
                         "style": "mute", "kind": "choice", "help": v.get("about", "")})
    elif step == "quant":
        q = app.cat.quants(wz.e)
        sizes = q.get("sizes") or []
        if q["state"] == "loading" and not sizes:
            rows.append({"key": "wait", "label": f"{g.spin[int(time.time() * 8) % len(g.spin)]} asking Hugging Face",
                         "value": "", "style": "mute", "kind": "info", "help": ""})
        elif q["state"] == "error" and not sizes:
            rows.append({"key": "retry", "label": f"{g.no} {q['err']}", "value": "Enter tries again", "style": "bad",
                         "kind": "action", "help": "The Hub could not be reached."})
        for t in sizes:
            ft = app.fit_of(wz.e, t)
            state, sst = M.installed_state(t)
            rows.append({"key": ("size", t["label"]), "label": f"{sym(g, ft['sym'])} {t['label']}",
                         "value": f"{t['download'] / 1e9:6.1f} GB  {ft['short']:<14} {state}", "style": ft["style"],
                         "kind": "choice", "t": t,
                         "help": ft["words"] + ". " + (t.get("about") or "") +
                         (" It is downloaded at the end of the setup." if not t.get("installed") else "")})
    elif step == "cards":
        for opt in wz.card_options():
            on = opt["gpus"] == f["gpus"] and (opt["gpus"] != 1 or opt["card"] == f["card"]) and \
                (opt["gpus"] == 1 or (opt.get("layout", "split") == f["layout"] and
                                      (not f.get("cards") or opt.get("cards") == f["cards"])))
            rows.append({"key": ("card", opt["card"], opt["gpus"], opt.get("layout")), "label": f"{g.on if on else g.off} {opt['label']}",
                         "value": opt["note"], "style": opt["style"], "kind": "choice", "opt": opt,
                         "help": {"replicas": "A full copy of the model on each card behind one server: twice "
                                              "the chats at once, each copy with its own memory.",
                                  "split": "One engine whose layers are split between the cards: for a model too big "
                                           "for one, or more context. The split point is set on Parameters.",
                                  "helper": "The model on the first card; the second keeps more of its experts (a "
                                            "helper cache, size on Parameters) and is free for image jobs.",
                                  "tensor": "Both cards run every layer, each half of it: up to four chats decode "
                                            "faster than on the split, prompts read slower, no image generation; from "
                                            "six chats the split is faster. On four cards or more, a pair on each two "
                                            "behind one server, each pair its own chats (not yet run on four cards). "
                                            "A card pair that cannot run it goes back to the split."}
                         .get(opt.get("layout"), "One card leaves the others free for another model.")})
    elif step == "params":
        rc, rp = wz.recommend_now()
        rows += [
            {"key": "ctx", "label": "Context", "value": f"{g.left} {X.fmt_ctx(f['ctx'])} {g.right}", "style": "text",
             "kind": "cycle", "help": "The most tokens one chat may hold (prompt + answer). More context, more KV memory."},
            {"key": "par", "label": "Chats at once", "value": f"{g.left} {f['par']} {g.right}" +
             (f"  on each card, {f['par'] * f['gpus']} in all" if f["layout"] == "replicas" else
              f"  on each pair, {f['par'] * (f['gpus'] // 2)} in all" if f["layout"] == "tensor" and f["gpus"] > 2
              else ""),
             "style": "text", "kind": "cycle",
             "help": "How many requests are answered together; each gets its own context."},
            {"key": "kv", "label": "KV cache", "value": f"{g.left} {f['kv'] or 'as configured'} {g.right}" +
             (f"   {X.KV_LABEL[f['kv']]}" if f["kv"] in getattr(X, "KV_LABEL", {}) else "")
             if len(wz.kv_choices()) > 1 else "set by this family",
             "style": ("warn" if getattr(X, "KV_ACCURACY", {}).get(f["kv"]) == "lossy" and f["kv"] != "int8" else
                       "text") if len(wz.kv_choices()) > 1 else "mute",
             "kind": "cycle" if len(wz.kv_choices()) > 1 else "info",
             "help": ("How the attention cache is stored. " + f"{f['kv']}: {X.KV_WORDS[f['kv']]}."
                      if f["kv"] in getattr(X, "KV_WORDS", {}) else
                      "How the attention cache is stored: int8 halves fp16's memory at almost no cost; q4_0 and k8v4 "
                      "hold even more context.")},
            *([{"key": "ple", "label": "N-gram table",
                "value": f"{g.left} {getattr(X, 'PLE_WORDS', {}).get(f['ple'] or 'disk', f['ple'] or 'disk')} {g.right}", "style": "text",
                "kind": "cycle",
                "help": "Held in RAM, prompts start a little sooner (about 2-9%; decode the same). It takes the "
                        "table's size in RAM (about 11 GiB for Qwen4, 27 for Flash-Next), locked there when the "
                        "system allows it (ulimit -l unlimited)."}] if wz.ple_choices() else []),
            {"key": "extra", "label": "Custom flags", "value": f["extra"] or "(none)", "style": "text" if f["extra"]
             else "mute", "kind": "text", "help": "Extra engine flags, e.g. --prefill 2048. Enter types them; a flag "
                                                 "given here replaces the config's own."},
            *([{"key": "split_at", "label": "Split at layer" if f["gpus"] <= 2 else "Split points",
                "value": split_words(g, f, wz.layers()), "style": "text",
                "kind": "cycle" if f["gpus"] <= 2 else "text",
                "help": "Where the layers move to the second card. Lower puts more on the second card (more room "
                        "for context on the first)." if f["gpus"] <= 2 else
                        f"The first layer of each later card, {f['gpus'] - 1} rising numbers such as 16,32 (Enter "
                        "types them; empty shares the layers evenly)."}]
              if f["layout"] == "split" and f["gpus"] > 1 else []),
            *([{"key": "shared", "label": "Shared pass", "value": f"{g.left} {'on' if f['shared'] else 'off'} {g.right}",
                "style": "text", "kind": "cycle",
                "help": "With several chats, a long prompt is read while the others keep answering (their work "
                        "rides in the prompt's passes): about 25% more tokens and half the wait for the first one "
                        "when prompts keep arriving."}]
              if f["layout"] == "split" and f["gpus"] > 1 and wz.shared_ok() else []),
            *([{"key": "helper_mib", "label": "Helper cache", "value": f"{g.left} {f['helper_mib']} MiB {g.right}",
                "style": "text", "kind": "cycle", "help": "How much of the second card holds extra experts."}]
              if f["layout"] == "helper" else []),
            {"key": "rec", "label": "Use recommended", "value": f"{X.fmt_ctx(rc)} x {rp}", "style": "accent",
             "kind": "action", "help": "The most chats whose KV stays a modest share of VRAM at 128K or more, then "
                                       "the largest context that fits."},
            cont]
    elif step == "options":
        tone = {"exact": "ok", "bits": "text", "lossy": "warn"}
        opts = wz.options()
        pick = {o["key"]: f["options"].get(o["key"], o["current"]) for o in opts}
        w = max((len(X.option_words(o, pick[o["key"]])) for o in opts), default=0)    # the labels in one column
        for o in opts:
            v = pick[o["key"]]
            short, long_ = X.ACCURACY[o["accuracy"]]
            changed = v != o["current"]
            rows.append({"key": ("opt", o["key"]), "label": o["title"] + (" *" if changed else ""),
                         "value": f"{g.left} {X.option_words(o, v).ljust(w)} {g.right}   {short}",
                         "style": tone[o["accuracy"]],
                         "kind": "cycle", "help": f"{o['about']} {short.capitalize()}: {long_[:1].lower()}{long_[1:]}" +
                         (f" (was {X.option_words(o, o['current'])})" if changed else "")})
        rows.append(cont)
    elif step == "vision":
        rows.append({"key": "vision", "label": "Pictures and video", "value": f"{g.left} {f['vision']} {g.right}",
                     "style": "text", "kind": "cycle",
                     "help": "off: text only. images: chats may include pictures. video: video clips too, sampled "
                             "into frames."})
        if f["vision"] == "video":
            vo = f["video"]
            rows += [
                {"key": "fps", "label": "Frames a second", "value": f"{g.left} {vo.get('fps')} {g.right}",
                 "style": "text", "kind": "cycle", "help": "How many frames a second of video becomes."},
                {"key": "frames", "label": "Most frames", "value": f"{g.left} {vo.get('max_frames')} {g.right}",
                 "style": "text", "kind": "cycle", "help": "A longer video is sampled evenly down to this."},
                {"key": "ftok", "label": "Tokens a frame", "value": f"{g.left} {vo.get('frame_tokens')} {g.right}",
                 "style": "text", "kind": "cycle", "help": "Smaller frames: more of them fit, less detail."}]
        rows.append(cont)
    elif step == "images":
        on = f["images"]
        rows += [
            {"key": "images", "label": "Image generation", "value": f"{g.left} {on or 'off'} {g.right}",
             "style": "text", "kind": "cycle",
             "help": "Qwen-Image-2.1-Turbo beside the chat model on the same card: POST /v1/images/generations. "
                     "It keeps 5.5 GiB of VRAM for itself. Q8_0 is the best quality (about 20 GB download)."},
            {"key": "uncensored", "label": "Uncensored build", "value": "yes" if f["uncensored"] else "no",
             "style": "text" if on else "mute", "kind": "toggle", "help": "The uncensored fine-tune of the image "
                                                                         "model, or the original."},
            cont]
    elif step == "access":
        rows += [
            {"key": "network", "label": "Who can connect", "value": f"{g.left} {'local network' if f['network'] else 'this machine only'} {g.right}",
             "style": "warn" if f["network"] and not f["api_key"] else "text", "kind": "toggle",
             "help": "This machine only: 127.0.0.1. Local network: every interface (0.0.0.0) - other computers can "
                     "use it, so an API key is wise."},
            {"key": "port", "label": "Port", "value": f["port"], "style": "text", "kind": "text",
             "help": "The port clients connect to (1024-65535)."},
            {"key": "api_key", "label": "API key", "value": f"{g.ok} required" if f["api_key"] else f"{g.dash} off",
             "style": "ok" if f["api_key"] else "mute", "kind": "toggle",
             "help": "When on, every request must send the key: Authorization: Bearer KEY (or x-api-key)."}]
        if f["api_key"]:
            rows.append({"key": "keyshow", "label": "  key", "value": f["key"], "style": "accent", "kind": "action",
                         "help": "Enter makes a new key. Copy it now: clients need it; it is kept in the config."})
        rows += [{"key": "aliases", "label": "Other names", "value": f["aliases"] or "(none)",
                  "style": "text" if f["aliases"] else "mute", "kind": "text",
                  "help": "Model names clients may ask for besides its own, comma-separated."}, cont]
    elif step == "finish":
        rows += [
            {"key": "save", "label": "Save as a preset", "value": f"{g.ok} yes" if f["save"] else f"{g.dash} no",
             "style": "ok" if f["save"] else "mute", "kind": "toggle",
             "help": "A preset starts this model with these settings later, from Presets."}]
        if f["save"]:
            rows.append({"key": "name", "label": "  name", "value": f["name"] or "(type a name)",
                         "style": "text" if f["name"] else "warn", "kind": "text",
                         "help": "Letters, digits, . _ - (48 at most)."})
        rows += [
            {"key": "start", "label": "Start it now", "value": f"{g.ok} yes" if f["start"] else f"{g.dash} no",
             "style": "ok" if f["start"] else "mute", "kind": "toggle", "help": "Start the model when it is ready."},
            {"key": "do", "label": f"{finish_word(wz)} {g.right}", "value": "", "style": "accent", "kind": "action",
             "help": "Does the steps above, in order. A download can take a while; it resumes if it is stopped."}]
    return rows


def finish_word(wz) -> str:
    f = wz.f
    parts = []
    if wz.m is None:
        parts.append("Install")
    elif not f["save"] and not f["start"]:
        parts.append("Save settings")
    if f["save"]:
        parts.append("save preset")
    if f["start"]:
        parts.append("start")
    s = ", ".join(parts)
    return s[0].upper() + s[1:] if s else "Finish"


def selectable(rows) -> list[int]:
    return [i for i, r in enumerate(rows) if r["kind"] != "info"]


def wizard_body(app, cv, top, bottom, x0, cw) -> None:
    g, wz = app.g, app.wizard
    rows = wiz_rows(app, wz)
    sel = selectable(rows)
    if sel and wz.idx not in sel:
        wz.idx = sel[0]
    n_steps = len([s for s in M.STEPS if not wz.skipped(s)])
    pos = len([s for s in M.STEPS[:wz.step + 1] if not wz.skipped(s)])
    cv.segs(top, x0, [(f"Step {pos} of {n_steps}  ", "mute"), (M.STEP_TITLE[wz.name], "head"),
                      (f"   {wz.where()}", "mute")], cw)
    intro = {
        "family": "Pick a model family: the architecture the engine runs.",
        "model": "Pick a model: the same family from different makers, quantizers and fine-tuners.",
        "quant": "Pick a quant: smaller downloads fit more easily, larger ones answer better.",
        "cards": "Pick where it runs.",
        "params": "How much it holds and how many chats it answers at once.",
        "options": "The engine's own switches. Each says what it costs: same answers, same quality, or less accurate.",
        "vision": "Whether chats may include pictures and video.",
        "images": "Add an image generator beside the chat model.",
        "access": "Who may connect, on which port, and whether they need a key.",
        "finish": "Check the plan, then go."}[wz.name]
    cv.put(top + 1, x0, intro, "mute", cw)
    y = top + 3
    lw = max(16, min(max((len(r["label"]) for r in rows if r["value"]), default=0) + 3, cw // 2))
    help_h = 4
    room = bottom - y - help_h - (4 if wz.name in ("params", "finish") else 0)
    off = app.scroll.get("wiz", 0)
    if wz.idx < off:
        off = wz.idx
    elif wz.idx >= off + room:
        off = wz.idx - room + 1
    app.scroll["wiz"] = off = max(0, off)
    for i, r in enumerate(rows[off:off + room]):
        j = off + i
        on = j == wz.idx
        editing = wz.edit is not None and wz.edit[0] == r["key"] and on
        if r["kind"] in ("choice", "action") and not r["value"]:
            if on:
                cv.fill(y, x0, min(cw, lw + 30), "sel")
            cv.put(y, x0 + 1, r["label"], "sel" if on else r["style"] if r["kind"] == "action" else "text", cw - 1)
        else:
            if on:
                cv.fill(y, x0, lw, "sel")
            cv.put(y, x0 + 1, r["label"], "sel" if on else "text", lw - 1)
            if editing:
                buf = wz.edit[1]
                cv.put(y, x0 + lw + 1, buf + g.caret, "accent", cw - lw - 1)
            else:
                cv.put(y, x0 + lw + 1, r["value"], r["style"] if not on or r["style"] != "text" else "accent",
                       cw - lw - 1)
        y += 1
    if len(rows) > off + room:
        cv.put(y, x0 + 1, f"{g.more} {len(rows) - off - room} more", "mute")
    y += 1
    if wz.name == "params":
        ft = wz.fit_now()
        if ft is not None:
            share = ft.get("share")
            cv.put(y, x0 + 1, "KV share of VRAM", "mute", lw - 1)
            gauge(app, cv, y, x0 + lw + 1, 20, share, "bad" if ft["tier"] == 3 else "warn" if not ft["ok"] else
                  "accent")
            cv.put(y, x0 + lw + 23, f"{share * 100:.0f}%   KV {ft['kv'] / 2 ** 30:.1f} GiB", "text")
            fits = wz.fit_ok(ft)
            cv.segs(y + 1, x0 + 1, [(f"{g.ok if fits and ft['tier'] == 0 else g.part if fits else g.no} ",
                                     "ok" if fits and ft["tier"] == 0 else "warn" if fits else "bad"),
                                    (ft["words"] + (f" · {ft['note']}" if ft.get("note") else ""), "text")], cw - 2)
    if wz.name == "finish":
        for i, (line, st) in enumerate(wz.plan_text()):
            for j, part in enumerate(wrap(line, cw - 6)):
                if y >= bottom - help_h:
                    break
                cv.segs(y, x0 + 1, [(f"{i + 1}. " if j == 0 else "   ", "mute"), (part, st)], cw - 2)
                y += 1
    # the help for the row under the cursor, and the error
    hy = bottom - help_h + 1
    cv.hline(hy - 1, x0, cw)
    r = rows[wz.idx] if rows and 0 <= wz.idx < len(rows) else None
    if wz.err:
        cv.put(hy, x0, f"{g.no} {wz.err}", "bad", cw)
        hy += 1
    if r is not None and r.get("help"):
        for i, line in enumerate(wrap(r["help"], cw)[:bottom - hy + 1]):
            cv.put(hy + i, x0, line, "mute")


# ------------------------------------------------------------------------------------------------------ overlays
def overlay(app, cv) -> None:
    ov = app.overlay
    if ov["kind"] == "help":
        help_overlay(app, cv)
    elif ov["kind"] == "confirm":
        confirm_overlay(app, cv, ov)
    elif ov["kind"] == "input":
        input_overlay(app, cv, ov)


def _dialog(cv, lines_h, title, w=None):
    w = min(cv.w - 4, w or 70)
    h = min(cv.h - 2, lines_h + 4)
    y, x = (cv.h - h) // 2, (cv.w - w) // 2
    cv.box(y, x, h, w, "accent", title)
    return y, x, h, w


def confirm_overlay(app, cv, ov) -> None:
    body = []
    for line in ov["lines"]:
        body += wrap(line, min(cv.w - 4, 70) - 6) if line else [""]
    y, x, h, w = _dialog(cv, len(body) + 2, ov["title"])
    for i, line in enumerate(body[:h - 5]):
        cv.put(y + 2 + i, x + 3, line, "text", w - 6)
    bx = x + 3
    by = y + h - 2
    for i, (key, label, style) in enumerate(ov["buttons"]):
        on = i == ov["sel"]
        txt = f" {label} "
        cv.put(by, bx, txt, "sel" if on else style, w - (bx - x) - 2)
        bx += len(txt) + 2


def input_overlay(app, cv, ov) -> None:
    y, x, h, w = _dialog(cv, 4, ov["title"], 60)
    cv.put(y + 2, x + 3, ov["prompt"], "mute", w - 6)
    cv.put(y + 3, x + 3, ov["buf"] + app.g.caret, "accent", w - 6)
    if ov.get("err"):
        cv.put(y + 4, x + 3, f"{app.g.no} {ov['err']}", "bad", w - 6)
    cv.segs(y + h - 2, x + 3, [("Enter", "key"), (" ok   ", "mute"), ("Esc", "key"), (" cancel", "mute")], w - 6)


HELP = [
    ("Everywhere", [("1-6", "go to a section"), ("Tab", "sidebar / content"), ("n", "new setup (the wizard)"),
                    ("?", "this help"), ("q  Ctrl-C", "quit (servers keep running)")]),
    ("Lists", [("↑↓  j k", "move"), ("PgUp PgDn  g G", "page, top, end"), ("Enter", "the main action"),
               ("Esc", "back")]),
    ("Running", [("s", "stop the server"), ("r", "restart it"), ("e", "change its settings"), ("l", "its log"),
                 ("o", "one address for every model (router) on / off")]),
    ("Presets", [("Enter", "start"), ("e", "edit in the setup"), ("x", "delete")]),
    ("Models", [("←→", "families › models › quants"), ("Enter", "set it up (the wizard)"),
                ("i", "install the quant"), ("r", "ask Hugging Face again")]),
    ("Installed", [("Enter", "start"), ("s", "stop"), ("e", "change settings"), ("p", "save as preset"),
                   ("u", "update to the Hub's newer files"), ("c", "check the Hub"), ("x", "remove")]),
    ("Bench", [("←→", "change a field"), ("Space", "pick a value to compare"), ("Enter", "start"),
               ("s", "stop the run"), ("x", "remove a result")]),
    ("Setup", [("↑↓", "move"), ("←→", "change a value"), ("Enter", "choose / type / do"), ("Esc", "a step back")]),
    ("Symbols", [("✓ fits", "all in VRAM"), ("~ RAM", "part held in RAM, slower"), ("✗", "does not fit"),
                 ("● ○", "running / installed, stopped")]),
]


def help_overlay(app, cv) -> None:
    g = app.g
    lines = []
    for sect, keys in HELP:
        lines.append([(sect.upper(), "head")])
        for k, d in keys:
            k = k.replace("✓", g.ok).replace("✗", g.no).replace("●", g.on).replace("○", g.off) \
                .replace("↑↓", g.ud).replace("←→", g.lr)
            d = d.replace("›", g.right)
            lines.append([(f"  {k:<16}", "key"), (d, "text")])
    cols = 2 if cv.w >= 100 else 1
    if cols == 2:                                  # sections kept whole, the columns as even as they go
        heads = [i for i, ln in enumerate(lines) if ln[0][1] == "head"][1:]
        split = min(heads, key=lambda i: max(i, len(lines) - i))
        parts = [lines[:split], lines[split:]]
    else:
        parts = [lines]
    w = min(cv.w - 4, 48 * cols + 4)
    rows = max(len(p_) for p_ in parts)
    # the logo's chip, the name and version above the keys: only where every key still fits beside it
    top = len(g.logo) + 1 if g.logo and rows + 4 + len(g.logo) + 1 <= cv.h - 2 else 0
    h = min(cv.h - 2, rows + 4 + top)
    y, x = (cv.h - h) // 2, (cv.w - w) // 2
    cv.box(y, x, h, w, "accent", "Keys")
    for i, row in enumerate(g.logo if top else ()):
        cv.put(y + 2 + i, x + 3, row, "brand")
    if top:
        cv.segs(y + 2, x + 10, [("XeWay ", "head"), (app.version, "mute")], w - 13)
        cv.put(y + 3, x + 10, "Large open-weight AI models on your own Intel Arc GPUs", "text", w - 13)
    for c, part in enumerate(parts):
        for i, segs in enumerate(part[:h - 4 - top]):
            cv.segs(y + 2 + top + i, x + 3 + c * 48, segs, 46)
    cv.segs(y + h - 1, x + 3, [(" Esc", "key"), (" closes ", "mute")], w - 6)
