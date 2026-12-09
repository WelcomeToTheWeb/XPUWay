"""The XeWay TUI: state and input.  views.py draws it; model.py holds the live data, jobs, catalog and wizard.
run(X) is the entry point (`X` is the xeway module)."""
import os
import signal
from pathlib import Path

from . import model as M
from . import views as V
from .canvas import Canvas
from .theme import Glyphs, color_wanted, curses_attrs, utf8_wanted

SECTION_KEYS = [k for k, _ in V.SECTIONS]


class App:
    def __init__(self, X, glyphs=None, live=None, catalog=None, jobs=None):
        self.X = X
        self.g = glyphs or Glyphs(True)
        self.version = getattr(X, "__version__", "")
        self.live = live or M.Live(X)
        self.cat = catalog or M.Catalog(X)
        self.jobs = jobs or M.Jobs()
        self.section = "running"
        self.focus = "side"
        self.running_i = self.presets_i = self.installed_i = 0
        self.mcol, self.gi, self.vi, self.ti = 0, 0, 0, 0
        self.log_i, self.log_scroll = 0, 0
        self.scroll: dict = {}
        self.wizard: M.Wizard | None = None
        self.overlay: dict | None = None
        self.quit = False
        self.live_view = self.live.view()
        self._fit_cache: dict = {}
        self._log_cache: dict = {}
        self._cards_cache = None
        self.page = 10
        # the Bench section's form: model, test, request counts, rounds, the setting to compare and its values
        self.bench = {"row": 0, "model": None, "test": 0, "at": 2, "rounds": 1, "cmp": 0, "vi": 0, "values": set(),
                      "flags": "", "list_i": 0}
        self._bench_cache = {"t": 0.0, "jobs": [], "toggles": {}}

    # -------------------------------------------------------------------------------------------- derived data
    def tick(self) -> None:
        self.live_view = self.live.view()
        self.jobs.finish()

    def cards(self) -> list[tuple[str, str]]:
        """(PCI address, name) of every Intel card, in xeN order."""
        if self._cards_cache is None:
            try:
                pcis = [p for p, _sys in self.X._intel_cards()]
            except Exception:
                pcis = []
            names = {c.get("pci"): c.get("name") for c in self.live_view["cards"]}
            self._cards_cache = [(p, names.get(p) or "Intel card") for p in pcis]
        return self._cards_cache

    def host(self) -> dict:
        return self.X.host_memory(self.live_view["cards"] or None)

    def host_words(self) -> list[str]:
        cards = self.live_view["cards"]
        if not cards:
            return []
        names = {c.get("name", "card") for c in cards}
        h = self.host()
        return [f"{len(cards)} x {'/'.join(sorted(names))}"[:30], f"{h['vram'] / 2 ** 30:.0f} GiB VRAM",
                f"{h['ram'] / 2 ** 30:.0f} GiB RAM"]

    def host_line(self) -> str:
        h = self.host()
        return (f"This machine: {h['cards']} card{'s' if h['cards'] != 1 else ''}, "
                f"{h['card_vram'] / 2 ** 30:.0f} GiB VRAM each, {h['ram'] / 2 ** 30:.0f} GiB RAM")

    def ram(self):
        for sn in self.live_view["snaps"]:
            st = sn["st"] if isinstance(sn["st"], dict) else {}
            r = (st.get("machine") or {}).get("ram") or {}
            if r.get("total_gib"):
                return r.get("used_gib", 0), r["total_gib"]
        try:
            mi = {}
            with open("/proc/meminfo") as fh:
                for line in fh:
                    k, v = line.split(":", 1)
                    mi[k] = int(v.split()[0]) * 1024
            return (mi["MemTotal"] - mi["MemAvailable"]) / 2 ** 30, mi["MemTotal"] / 2 ** 30
        except (OSError, KeyError, ValueError):
            return None

    def fit_of(self, e: dict, t: dict) -> dict:
        h = self.host()
        k = (e["family"], t["label"], h.get("cards"), h.get("vram_use"), h.get("ram_use"))
        if k not in self._fit_cache:
            self._fit_cache[k] = M.quant_fit(self.X, e, t, h)
        return self._fit_cache[k]

    def installed_by_group(self) -> dict:
        out: dict = {}
        for m in self.live_view["models"]:
            if m.get("error"):
                continue
            fam = self.X.family_of(m)
            if fam:
                out[fam.get("group")] = out.get(fam.get("group"), 0) + 1
        return out

    def log_sources(self) -> list[tuple[str, Path | None]]:
        out = [("Activity", None)]
        try:
            out += [(n, Path(p)) for n, p in self.X.logs()]
        except Exception:
            pass
        return out

    def log_lines(self, src) -> list[str]:
        name, path = src
        if path is None:
            return [f"{t}  {m}" for t, m in list(self.jobs.log)]
        try:
            st = path.stat()
        except OSError:
            return [f"! {path} cannot be read"]
        k = (str(path), st.st_size, st.st_mtime)
        if self._log_cache.get("k") != k:
            self._log_cache = {"k": k, "lines": self.X.log_tail(2000, path)}
        return self._log_cache["lines"]

    def layout(self) -> tuple:
        """What the screen is made of: when it changes the whole screen is repainted, so no cell of the old layout
        can stay behind on a terminal that missed an update."""
        wz = self.wizard
        return (self.section, self.focus, None if wz is None else (wz.step, wz.edit is not None),
                None if self.overlay is None else self.overlay["kind"], self.mcol if self.section == "models" else 0,
                self.log_i if self.section == "log" else 0)

    def crumb(self) -> str:
        g = self.g
        if self.wizard is not None:
            wz = self.wizard
            what = f"preset {wz.preset_name}" if wz.preset_name else \
                "settings" if wz.m is not None and wz.t is None else "new model"
            return f"Setup {g.right} {what}"
        title = dict(V.SECTIONS)[self.section]
        if self.section == "models":
            gr = self.cat.groups()
            if 0 <= self.gi < len(gr):
                title += f" {g.right} {gr[self.gi][1]}"
                if self.mcol >= 1:
                    vs = self.cat.models(gr[self.gi][0])
                    if 0 <= self.vi < len(vs):
                        title += f" {g.right} {V.model_name(vs[self.vi])}"
        return title

    def hints(self) -> list[tuple[str, str]]:
        g = self.g
        arrow = "→" if g.lr == "←→" else ">"
        return [(k.replace("↑↓", g.ud).replace("←→", g.lr).replace("→", arrow), d) for k, d in self._hints()]

    def _hints(self) -> list[tuple[str, str]]:
        if self.overlay is not None:
            k = self.overlay["kind"]
            return [("←→", "choose"), ("Enter", "ok"), ("Esc", "cancel")] if k == "confirm" else \
                [("Enter", "ok"), ("Esc", "cancel")] if k == "input" else [("Esc", "close")]
        if self.wizard is not None:
            wz = self.wizard
            if wz.edit is not None:
                return [("type", "to edit"), ("Enter", "keep"), ("Esc", "cancel"), ("Ctrl-U", "clear")]
            return [("↑↓", "move"), ("←→", "change"), ("Enter", "choose"), ("Esc", "back"), ("Ctrl-X", "leave setup")]
        if self.focus == "side":
            return [("↑↓", "section"), ("Enter →", "open"), ("1-6", "jump"), ("n", "new setup")]
        s = self.section
        nav = [("↑↓", "move")]
        if s == "running":
            return nav + [("s", "stop"), ("r", "restart"), ("e", "settings"), ("l", "log"), ("o", "one address"),
                          ("Tab", "sidebar")]
        if s == "presets":
            return nav + [("Enter", "start"), ("e", "edit"), ("x", "delete"), ("n", "new")]
        if s == "models":
            return [("↑↓", "move"), ("←→", "column"), ("Enter", "set up"), ("i", "install"), ("r", "refresh")]
        if s == "installed":
            return nav + [("Enter", "start"), ("s", "stop"), ("e", "settings"), ("p", "preset"), ("u", "update"),
                          ("c", "check Hub"), ("x", "remove")]
        if s == "bench":
            b = self.bench
            if b["row"] == self.BENCH_VALUES:
                tg = self.bench_toggle()
                if tg and tg.get("text"):
                    return nav + [("Enter", "type the flags"), ("Tab", "sidebar")]
                return nav + [("←→", "value"), ("Space", "pick it"), ("Tab", "sidebar")]
            if b["row"] == self.BENCH_START:
                return nav + [("Enter", "start"), ("s", "stop the run"), ("Tab", "sidebar")]
            if b["row"] > self.BENCH_START:
                return nav + [("s", "stop the run"), ("x", "remove result"), ("Tab", "sidebar")]
            return nav + [("←→", "change"), ("Enter", "next"), ("Tab", "sidebar")]
        return [("←→", "log"), ("↑↓", "scroll"), ("G", "end"), ("Tab", "sidebar")]

    # -------------------------------------------------------------------------------------------- input
    def key(self, k) -> None:
        """One key: an int from curses (or a 1-character str in the tests)."""
        if isinstance(k, str):
            k = {"UP": 259, "DOWN": 258, "LEFT": 260, "RIGHT": 261, "ENTER": 10, "ESC": 27, "TAB": 9,
                 "BTAB": 353, "PGUP": 339, "PGDN": 338, "HOME": 262, "END": 360, "BS": 263}.get(k, None) or ord(k)
        if k == 3:                                       # Ctrl-C
            return self.ask_quit()
        if self.overlay is not None:
            return self.key_overlay(k)
        if self.wizard is not None:
            return self.key_wizard(k)
        ch = chr(k) if 32 <= k < 127 else ""
        if ch == "q":
            return self.ask_quit()
        if ch == "?":
            self.overlay = {"kind": "help"}
            return
        if ch in "123456" and ch:
            self.section, self.focus = SECTION_KEYS[int(ch) - 1], "main"
            return
        if ch == "n":
            return self.open_wizard()
        if k == 9 or k == 353:
            self.focus = "main" if self.focus == "side" else "side"
            return
        if self.focus == "side":
            i = SECTION_KEYS.index(self.section)
            if k in (259, ord("k")):
                self.section = SECTION_KEYS[(i - 1) % len(SECTION_KEYS)]
            elif k in (258, ord("j")):
                self.section = SECTION_KEYS[(i + 1) % len(SECTION_KEYS)]
            elif k in (10, 13, 261, ord("l"), 343):
                self.focus = "main"
            return
        getattr(self, "key_" + self.section)(k, ch)

    def move(self, attr: str, k: int, n: int) -> bool:
        """↑↓ j k PgUp PgDn g G Home End on a list of `n`."""
        i = getattr(self, attr)
        d = {259: -1, ord("k"): -1, 258: 1, ord("j"): 1, 339: -self.page, 338: self.page}.get(k)
        if d is not None:
            setattr(self, attr, max(0, min(n - 1, i + d)))
            return True
        if k in (ord("g"), 262):
            setattr(self, attr, 0)
            return True
        if k in (ord("G"), 360):
            setattr(self, attr, max(0, n - 1))
            return True
        return False

    def back_to_side(self, k) -> bool:
        if k in (27, 260, ord("h")):
            self.focus = "side"
            return True
        return False

    def key_running(self, k, ch) -> None:
        snaps = self.live_view["snaps"]
        if ch == "o":
            return self.ask_router()
        if self.move("running_i", k, len(snaps)) or self.back_to_side(k) or not snaps:
            return
        sv = snaps[min(self.running_i, len(snaps) - 1)]["running"]
        m = self.model_by_id(sv["id"])
        if ch == "s":
            self.confirm(f"Stop {self.name_of(sv['id'])}?",
                         [f"Clients on port {sv['port']} lose it until it starts again.",
                          "Other servers keep running."],
                         [("stop", "Stop it", "bad")], lambda: self.do_stop(sv))
        elif ch == "r":
            if m is None:
                self.jobs.say(f"! {self.name_of(sv['id'])} is not an XeWay config: restart it where it was started")
                return
            self.confirm(f"Restart {self.name_of(sv['id'])}?",
                         ["It stops, then loads again with the settings in its config (this takes a few minutes)."],
                         [("go", "Restart", "warn")], lambda: self.do_start(m, [sv["pid"]]))
        elif ch == "e" and m is not None:
            self.open_wizard(model=m)
        elif ch == "l" or k in (10, 13):
            srcs = self.log_sources()
            self.log_i = next((i for i, (n, _p) in enumerate(srcs) if n == sv["id"]), 0)
            self.log_scroll, self.section = 0, "log"

    def ask_router(self) -> None:
        """o on Running: one address for every model (xeway router), on or off."""
        X, rs = self.X, self.X.router_settings()
        port = rs["port"]
        if rs["on"]:
            self.confirm(f"Turn the router on port {port} off?",
                         [f"Clients of port {port} lose every model behind it. A server moved behind it keeps its own "
                          "port until it starts again."],
                         [("off", "Turn it off", "warn")],
                         lambda: self.do_quick(lambda: (X.save_router(on=False), X.stop_router(say=lambda m: None)),
                                               "router off"))
            return
        held = next((sn["running"] for sn in self.live_view["snaps"] if sn["running"]["port"] == port), None)
        lines = [f"Every running model answers on port {port}; a request goes to the model its \"model\" names, and "
                 "the web page gets a model picker. Servers on other ports keep answering there too."]
        if held:
            lines.append(f"{self.name_of(held['id'])} listens on port {port} now: the router starts once it restarts "
                         f"behind it (r on it), on port {port + X.ROUTER_SHIFT}.")
        self.confirm(f"Serve every model on port {port}?", lines, [("on", "Turn it on", "ok")],
                     lambda: self.do_quick(lambda: (X.save_router(on=True), X.ensure_router(say=self.jobs.say)),
                                           "router on"))

    def key_presets(self, k, ch) -> None:
        ps = self.live_view["presets"]
        if self.move("presets_i", k, len(ps)) or self.back_to_side(k) or not ps:
            return
        p = ps[min(self.presets_i, len(ps) - 1)]
        m = self.model_by_id(p.get("model"))
        if ch == "x":
            self.confirm(f"Delete the preset {p['name']}?", [f"presets/{p['name']}.json is removed. The model and its "
                                                             "config stay."], [("del", "Delete", "bad")],
                         lambda: self.do_quick(lambda: self.X.delete_preset(p["name"]), f"preset {p['name']} deleted"))
            return
        if p.get("error"):
            self.jobs.say(f"! preset {p['name']} cannot be read: {p['error']}")
            return
        if m is None:
            self.jobs.say(f"! preset {p['name']}: its model {p.get('model')} is not installed")
            return
        if ch == "e":
            self.open_wizard(model=m, preset=p)
        elif k in (10, 13):
            self.start_preset(p, m)

    def key_installed(self, k, ch) -> None:
        groups = self.installed_groups()
        if self.move("installed_i", k, len(groups)) or self.back_to_side(k) or not groups:
            return
        gr = groups[min(self.installed_i, len(groups) - 1)]
        m = gr["base"]
        if m.get("error"):
            if ch == "x":
                self.ask_remove(m)
            return
        label = self.X.model_label(m)[0]
        sv = next((sn["running"] for sn in self.live_view["snaps"] if sn["running"]["id"] in gr["ids"]), None)
        if k in (10, 13):
            self.ask_start(m)
        elif ch == "s":
            if sv is None:
                self.jobs.say(f"{label} is not running")
            else:
                self.confirm(f"Stop {label}?", [f"Clients on port {sv['port']} lose it."],
                             [("stop", "Stop it", "bad")], lambda: self.do_stop(sv))
        elif ch == "e":
            self.open_wizard(model=m)
        elif ch == "p":
            self.ask_input("Save as a preset", f"A name for {label}'s current settings:",
                           m["id"].replace("xeway-", "")[:48],
                           lambda name: self.X.save_preset(name, self.X.preset_of(m)) and None,
                           "preset {} saved")
        elif ch == "x":
            self.ask_remove(m, gr["layouts"])
        elif ch == "c" and hasattr(self.X, "check_updates"):
            self.jobs.run("checking the Hub for newer model files",
                          lambda say, progress: self.X.check_updates(say=say),
                          lambda rows: self.jobs.note(
                              "the Hub: " + (", ".join(f"{self.name_of(u.get('config') or u['id'])} has an update"
                                                       for u in rows or [] if u["state"] == "update")
                                             or "every installed model is current"),
                              "warn" if any(u["state"] == "update" for u in rows or []) else "ok"))
        elif ch == "u" and hasattr(self.X, "update_size"):
            self.ask_update(m, gr, sv)

    def ask_update(self, m, gr, sv) -> None:
        """u on Installed: download again what the Hub changed for this model and make its packs again (update_size)."""
        X = self.X
        label = X.model_label(m)[0]
        u = next((X.update_of(i) for i in sorted(gr["ids"] | {m["id"]}) if X.update_of(i)), None)
        if u is None:
            self.jobs.say(f"{label}: no update known - c checks the Hub")
            return
        if sv is not None:
            self.jobs.say(f"! {label} is running: stop it first (s), then u")
            return
        mb = sum(c.get("size") or 0 for c in u["changed"]) / 1e9

        def job(say, progress):
            et = X.size_of_config(m)
            if et is None:
                return ("err", f"{label}: the Hub did not answer")
            try:
                ok = X.update_size(*et, say=say, progress=progress)
            except ValueError as ex:
                return ("err", str(ex))
            return ("ok", ok)

        def then(res):
            if res and res[0] == "err":
                self.jobs.say("! " + res[1])
            elif res:
                self.jobs.note(f"{label} updated - start it again to use the new files" if res[1] else
                               f"{label}: the update did not finish (see the Log)", "ok" if res[1] else "warn")

        self.confirm(f"Update {label}?",
                     [X.update_words(u), f"Downloads about {mb:.0f} GB, then makes its pack (and tensor halves) again.",
                      "The old files are moved aside, not deleted; its conversation saves too."],
                     [("go", "Update", "warn")],
                     lambda: self.jobs.run(f"updating {label}", job, then))

    def key_models(self, k, ch) -> None:
        groups = self.cat.groups()
        vs = self.cat.models(groups[self.gi][0]) if groups else []
        e = vs[self.vi] if vs and self.vi < len(vs) else None
        q = self.cat.quants(e) if e else None           # starts the Hub call the first time
        sizes = (q or {}).get("sizes") or []
        if k in (260, ord("h"), 27):
            if self.mcol == 0:
                self.focus = "side"
            else:
                self.mcol -= 1
            return
        if k in (261, ord("l")):
            self.mcol = min(2, self.mcol + 1) if e is not None or self.mcol < 1 else self.mcol
            return
        attr, n = [("gi", len(groups)), ("vi", len(vs)), ("ti", len(sizes))][self.mcol]
        old = getattr(self, attr)
        if self.move(attr, k, n):
            if getattr(self, attr) != old:
                if self.mcol == 0:
                    self.vi = self.ti = 0
                elif self.mcol == 1:
                    self.ti = 0
            return
        if ch == "r" and e is not None:
            self.cat.quants(e, refresh=True)
            self.jobs.note(f"asking Hugging Face for {e['title']}", "text")
            return
        if k in (10, 13):
            if self.mcol < 2:
                self.mcol = min(2, self.mcol + 1) if e is not None or self.mcol < 1 else self.mcol
                return
            if sizes:
                self.open_wizard(e=e, t=sizes[min(self.ti, len(sizes) - 1)])
            return
        if ch == "i" and self.mcol == 2 and sizes:
            self.ask_install(e, sizes[min(self.ti, len(sizes) - 1)])

    def key_log(self, k, ch) -> None:
        srcs = self.log_sources()
        if k in (27,):
            self.focus = "side"
        elif k in (260, ord("h")):
            if self.log_i == 0:
                self.focus = "side"
            else:
                self.log_i, self.log_scroll = self.log_i - 1, 0
        elif k in (261, ord("l")):
            self.log_i, self.log_scroll = min(len(srcs) - 1, self.log_i + 1), 0
        elif k in (259, ord("k")):
            self.log_scroll += 1
        elif k in (258, ord("j")):
            self.log_scroll = max(0, self.log_scroll - 1)
        elif k == 339:
            self.log_scroll += self.page
        elif k == 338:
            self.log_scroll = max(0, self.log_scroll - self.page)
        elif k in (ord("G"), 360):
            self.log_scroll = 0
        elif k in (ord("g"), 262):
            self.log_scroll = 10 ** 6
        if self.log_scroll:
            n = len(self.log_lines(srcs[min(self.log_i, len(srcs) - 1)]))
            self.log_scroll = min(self.log_scroll, max(0, n - 1))

    # -------------------------------------------------------------------------------------------- the benchmark
    BENCH_ROWS = ("Model", "Test", "At once", "Rounds", "Compare", "Values", "")
    BENCH_VALUES, BENCH_START = 5, 6

    def bench_mod(self):
        import sys
        here = str(getattr(self.X, "HERE", ""))
        if here and here not in sys.path:
            sys.path.insert(0, here)
        import xeway_bench
        return xeway_bench

    def bench_models(self) -> list:
        on = {sn["running"]["id"] for sn in self.live_view["snaps"]}
        ms = [m for m in self.live_view["models"] if not m.get("error")]
        return sorted(ms, key=lambda m: (m["id"] not in on, m["id"]))

    def bench_model(self):
        ms = self.bench_models()
        if not ms:
            return None
        b = self.bench
        m = next((x for x in ms if x["id"] == b["model"]), None) or ms[0]
        b["model"] = m["id"]
        return m

    def bench_jobs(self) -> list:
        import time
        c = self._bench_cache
        if time.monotonic() - c["t"] > 1.0:
            try:
                c["jobs"] = self.bench_mod().jobs(60)
            except Exception as ex:
                c["jobs"] = []
                self.jobs.say(f"! benchmark results: {ex}")
            c["t"] = time.monotonic()
        return c["jobs"]

    def bench_toggles(self) -> list:
        m = self.bench_model()
        if m is None:
            return []
        c = self._bench_cache["toggles"]
        if m["id"] not in c:
            try:
                c[m["id"]] = self.bench_mod().toggles(self.X, m)
            except Exception as ex:
                c[m["id"]] = []
                self.jobs.say(f"! the settings of {m['id']}: {ex}")
        return c[m["id"]]

    def bench_toggle(self):
        tg = self.bench_toggles()
        i = self.bench["cmp"]
        return tg[i - 1] if 1 <= i <= len(tg) else None

    def bench_active(self):
        return next((j for j in self.bench_jobs() if j.get("status") in ("starting", "running", "stopping")), None)

    def bench_spec(self) -> dict:
        B, b, m = self.bench_mod(), self.bench, self.bench_model()
        spec = {"model": m["id"], "test": B.TEST_KEYS[b["test"]], "at_once": B.AT_ONCE[b["at"]], "repeat": b["rounds"]}
        tg = self.bench_toggle()
        if tg:
            vals = [b["flags"].strip()] if tg.get("text") else \
                [v for v in tg["values"] if repr(v) in b["values"] and v != tg["current"]]
            spec["variants"] = B.compare_variants(self.X, m, tg["key"], vals)
        return spec

    def bench_plan(self) -> str:
        try:
            spec = self.bench_spec()
        except ValueError as ex:
            return str(ex)
        except Exception:
            return ""
        n = len(spec.get("variants") or [1])
        m = self.bench_model()
        on = {sn["running"]["id"] for sn in self.live_view["snaps"]}
        restarts = n - 1 + (0 if m["id"] in on else 1)
        return (f"{n} setting{'s' if n > 1 else ''} x {'/'.join(map(str, spec['at_once']))} at once" +
                (f" x {spec['repeat']} rounds" if spec["repeat"] > 1 else "") +
                (f"; the model restarts {restarts} time{'s' if restarts > 1 else ''}" if restarts else ""))

    def key_bench(self, k, ch) -> None:
        b = self.bench
        js = [j for j in self.bench_jobs()]
        n_rows = self.BENCH_START + 1 + len(js)
        if k == 27:
            self.focus = "side"
            return
        if k in (259, ord("k")):
            b["row"] = max(0, b["row"] - 1)
            if b["row"] == self.BENCH_VALUES and self.bench_toggle() is None:
                b["row"] -= 1
            return
        if k in (258, ord("j")):
            b["row"] = min(n_rows - 1, b["row"] + 1)
            if b["row"] == self.BENCH_VALUES and self.bench_toggle() is None:
                b["row"] += 1
            return
        if ch == "s":
            a = self.bench_active()
            if a is None:
                self.jobs.say("no benchmark is running")
                return
            self.confirm("Stop the benchmark?", [f"{a['id']}: its requests end, then the model's settings are put "
                                                 "back and what ran before runs again."], [("stop", "Stop", "bad")],
                         lambda: self.jobs.note("stopping the benchmark" if self.bench_mod().stop(a["id"]) else
                                                "it had finished", "ok"))
            return
        if b["row"] > self.BENCH_START:
            i = b["row"] - self.BENCH_START - 1
            if ch == "x" and 0 <= i < len(js):
                j = js[i]
                self.confirm(f"Remove the result {j['id']}?", ["Its figures and log are deleted."],
                             [("del", "Remove", "bad")],
                             lambda: (self.bench_mod().remove(j["id"]), self._bench_cache.update(t=0.0),
                                      self.jobs.note("result removed", "ok")))
            elif k in (260, ord("h")):
                self.focus = "side"
            return
        d = -1 if k in (260, ord("h")) else 1 if k in (261, ord("l")) else 0
        r = b["row"]
        B = self.bench_mod()
        if r == 0 and d:
            ms = self.bench_models()
            if ms:
                cur = self.bench_model()
                b["model"] = ms[(ms.index(cur) + d) % len(ms)]["id"]
                b["cmp"], b["values"], b["vi"] = 0, set(), 0
        elif r == 1 and d:
            b["test"] = (b["test"] + d) % len(B.TEST_KEYS)
        elif r == 2 and d:
            b["at"] = (b["at"] + d) % len(B.AT_ONCE)
        elif r == 3 and d:
            b["rounds"] = (b["rounds"] - 1 + d) % 3 + 1
        elif r == 4 and d:
            b["cmp"] = (b["cmp"] + d) % (len(self.bench_toggles()) + 1)
            b["values"], b["vi"] = set(), 0
        elif r == self.BENCH_VALUES:
            tg = self.bench_toggle()
            if tg is None:
                return
            if tg.get("text"):
                if k in (10, 13):
                    self.ask_input("Engine flags", "flags for the second run (the first runs as it is):", b["flags"],
                                   lambda v: b.update(flags=v), "flags: {}")
                return
            if d:
                b["vi"] = (b["vi"] + d) % len(tg["values"])
            elif ch == " " or k in (10, 13):
                v = tg["values"][b["vi"]]
                if v == tg["current"]:
                    self.jobs.say("that is the current setting: the first run measures it")
                else:
                    b["values"] ^= {repr(v)}
        elif r == self.BENCH_START and k in (10, 13):
            self.ask_bench()
        elif k in (10, 13):
            b["row"] = min(self.BENCH_START, r + 1)
            if b["row"] == self.BENCH_VALUES and self.bench_toggle() is None:
                b["row"] += 1
        elif r <= 4 and k in (260, ord("h")) and not d:
            self.focus = "side"

    def ask_bench(self) -> None:
        if self.bench_active():
            self.jobs.say("! a benchmark is running: wait for it, or stop it (s)")
            return
        m = self.bench_model()
        if m is None:
            self.jobs.say("! no model is installed")
            return
        try:
            spec = self.bench_spec()
        except ValueError as ex:
            self.jobs.say(f"! {ex}")
            return
        lines = [self.bench_plan(), "",
                 "The model's own settings are put back at the end, and what runs now runs again.",
                 "Chats to the model pause while it restarts."]

        def go():
            try:
                jid = self.bench_mod().start(self.X, spec)
            except (ValueError, OSError) as ex:
                self.jobs.say(f"! {ex}")
                return
            self._bench_cache["t"] = 0.0
            self.bench["row"] = self.BENCH_START + 1
            self.jobs.note(f"benchmark {jid} started: it carries on if the TUI closes", "ok")
        self.confirm(f"Benchmark {self.name_of(m['id'])}?", lines, [("go", "Start", "accent")], go)

    # -------------------------------------------------------------------------------------------- the wizard
    def open_wizard(self, model=None, preset=None, e=None, t=None) -> None:
        try:
            wz = M.Wizard(self.X, self.cat, self.host(), self.cards(), self.live_view["snaps"], model, preset)
        except Exception as ex:
            self.jobs.say(f"! the setup cannot open: {type(ex).__name__}: {ex}")
            return
        if e is not None:
            groups = [gk for gk, _t, _n in self.cat.groups()]
            wz.gi = groups.index(e["group"]) if e.get("group") in groups else 0
            wz.vi = next((i for i, v in enumerate(self.cat.models(groups[wz.gi])) if v["family"] == e["family"]), 0)
            wz.e = e
            if t is not None:
                wz.step = M.STEPS.index("quant")
                wz.take_quant(t)
            else:
                wz.goto("quant")
        elif model is None:
            wz.idx = self.gi if self.section == "models" else 0
        self.wizard = wz
        self.scroll["wiz"] = 0

    def key_wizard(self, k) -> None:
        wz = self.wizard
        rows = V.wiz_rows(self, wz)
        sel = V.selectable(rows)
        if wz.edit is not None:
            return self.key_edit(k, wz)
        if k == 24:                                       # Ctrl-X
            return self.ask_leave()
        if k == ord("q"):
            return self.confirm("Quit XeWay?", ["The setup is not finished: nothing has been written. Servers keep "
                                                 "running."], [("quit", "Quit", "bad")], self.set_quit)
        if k == 27:
            if wz.step == 0 or all(wz.skipped(s) for s in M.STEPS[:wz.step]):
                return self.ask_leave()
            wz.go(-1)
            return
        if k == ord("?"):
            self.overlay = {"kind": "help"}
            return
        if not sel:
            return
        if wz.idx not in sel:
            wz.idx = sel[0]
        pos = sel.index(wz.idx)
        if k in (259, ord("k")):
            wz.idx = sel[max(0, pos - 1)]
            return
        if k in (258, ord("j"), 9):
            wz.idx = sel[min(len(sel) - 1, pos + 1)]
            return
        if k in (262, ord("g")):
            wz.idx = sel[0]
            return
        if k in (360, ord("G")):
            wz.idx = sel[-1]
            return
        r = rows[wz.idx]
        if k in (260, 261, ord("h"), ord("l")):
            d = -1 if k in (260, ord("h")) else 1
            if r["kind"] in ("cycle", "toggle"):
                self.wiz_change(wz, r, d)
            elif k == 260 and wz.name in ("model", "quant", "cards"):
                wz.go(-1)
            return
        if k in (10, 13, 32):
            wz.err = ""
            if r["kind"] == "choice":
                self.wiz_choose(wz, r)
            elif r["kind"] in ("cycle", "toggle"):
                self.wiz_change(wz, r, 1)
            elif r["kind"] == "text":
                cur = {"extra": wz.f["extra"], "port": wz.f["port"], "aliases": wz.f["aliases"],
                       "name": wz.f["name"], "split_at": str(wz.f["split_at"] or "")}[r["key"]]
                wz.edit = (r["key"], cur)
            elif r["kind"] == "action":
                self.wiz_action(wz, r)

    def key_edit(self, k, wz) -> None:
        key, buf = wz.edit
        if k == 27:
            wz.edit = None
        elif k in (10, 13):
            if key == "port" and buf and not buf.isdigit():
                wz.err = "the port is a number"
                return
            if key == "split_at":
                pts = [x.strip() for x in buf.replace(" ", ",").split(",") if x.strip()]
                if not all(x.isdigit() for x in pts):
                    wz.err = "split points are layer numbers such as 16,32"
                    return
                wz.f["split_at"] = ",".join(pts) or None
                wz.edit, wz.err = None, ""
                return
            wz.f[key] = buf.strip() if key != "extra" else buf
            wz.edit, wz.err = None, ""
        elif k in (263, 127, 8):
            wz.edit = (key, buf[:-1])
        elif k == 21:                                     # Ctrl-U
            wz.edit = (key, "")
        elif k == 23:                                     # Ctrl-W
            wz.edit = (key, buf.rstrip().rsplit(" ", 1)[0] if " " in buf.rstrip() else "")
        elif 32 <= k < 127 and len(buf) < 200 and (key != "port" or chr(k).isdigit()) and \
                (key != "split_at" or chr(k) in "0123456789, "):
            wz.edit = (key, buf + chr(k))

    def wiz_choose(self, wz, r) -> None:
        key = r["key"]
        if key[0] == "group":
            wz.take_group(key[1])
        elif key[0] == "variant":
            wz.take_model_variant(key[1])
        elif key[0] == "size":
            wz.take_quant(r["t"])
        elif key[0] == "card":
            opt = r["opt"]
            if not opt["gpus"]:
                wz.err = opt["note"] or "no card can run it"
                return
            if opt.get("cards") != wz.f.get("cards"):
                wz.f["split_at"] = None              # other cards: the layers shared evenly again until set
            wz.f["gpus"], wz.f["card"] = opt["gpus"], opt["card"] or wz.f["card"]
            wz.f["cards"] = opt.get("cards") if opt["gpus"] > 1 else None
            wz.f["layout"] = opt.get("layout") or ("split" if opt["gpus"] > 1 else "one")
            rc, rp = wz.recommend_now()
            ft = wz.fit_now()
            if ft is None or not ft["ok"]:
                wz.f["ctx"], wz.f["par"] = rc, rp
            wz.go(1)

    def wiz_change(self, wz, r, d) -> None:
        f, X, key = wz.f, self.X, r["key"]
        if isinstance(key, tuple) and key[0] == "opt":
            o = next((x for x in wz.options() if x["key"] == key[1]), None)
            if o is not None:
                vals = o["values"]
                cur = f["options"].get(o["key"], o["current"])
                f["options"][o["key"]] = vals[((vals.index(cur) if cur in vals else 0) + d) % len(vals)]
            return
        if key == "ctx":
            wz.cycle("ctx", wz.contexts(), d)
        elif key == "par":
            wz.cycle("par", wz.concurrencies(), d)
        elif key == "kv":
            wz.cycle("kv", wz.kv_choices(), d)
        elif key == "shared":
            f["shared"] = not f["shared"]
        elif key == "ple":
            f["ple"] = f["ple"] or "disk"
            wz.cycle("ple", wz.ple_choices(), d)
        elif key == "split_at":
            n = wz.layers() or 64
            cur = int(f["split_at"]) if str(f["split_at"] or "").isdigit() else n // 2
            f["split_at"] = min(n - 1, max(1, cur + d))
        elif key == "helper_mib":
            wz.cycle("helper_mib", list(range(2000, 16001, 2000)) + [4000] if f["helper_mib"] not in
                     range(2000, 16001, 2000) else list(range(2000, 16001, 2000)), d)
        elif key == "vision":
            wz.cycle("vision", wz.vision_choices(), d)
        elif key in ("fps", "frames", "ftok"):
            name, choices = {"fps": ("fps", X.VIDEO_FPS), "frames": ("max_frames", X.VIDEO_FRAMES),
                             "ftok": ("frame_tokens", X.VIDEO_TOKENS)}[key]
            cur = f["video"].get(name)
            i = choices.index(cur) if cur in choices else 0
            f["video"][name] = choices[(i + d) % len(choices)]
        elif key == "images":
            wz.cycle("images", [None] + list(X.IMAGE_QUANTS[::-1]), d)
        elif key == "uncensored":
            f["uncensored"] = not f["uncensored"]
        elif key == "network":
            f["network"] = not f["network"]
        elif key == "api_key":
            wz.toggle_key()
        elif key in ("save", "start"):
            f[key] = not f[key]
            if key == "save" and f["save"] and not f["name"]:
                f["name"] = (wz.t or {}).get("id", (wz.m or {}).get("id", "")).replace("xeway-", "")[:48]

    def wiz_action(self, wz, r) -> None:
        key = r["key"]
        if key == "next":
            if wz.name == "params":
                ft = wz.fit_now()
                if not wz.fit_ok(ft):
                    wz.err = f"{self.X.fmt_ctx(wz.f['ctx'])} x {wz.f['par']} does not fit: {ft['words']}"
                    return
            wz.go(1)
        elif key == "rec":
            wz.f["ctx"], wz.f["par"] = wz.recommend_now()
        elif key == "keyshow":
            wz.f["key"] = self.X.new_api_key()
        elif key == "retry":
            self.cat.quants(wz.e, refresh=True)
        elif key == "do":
            self.wiz_finish(wz)

    def wiz_finish(self, wz) -> None:
        err = wz.check()
        if err:
            wz.err = err
            return
        if self.jobs.busy:
            wz.err = "another job is running: wait for it (see the status line)"
            return
        X, f = self.X, wz.f
        allow = None
        if f["start"] and wz.m is not None:
            try:
                plan = X.start_plan(X.previewed(wz.m, wz.settings()))
            except (ValueError, OSError) as ex:
                wz.err = str(ex)
                return
            if plan.get("error"):
                wz.err = plan["error"]
                return
            if plan["stop"]:
                names = ", ".join(self.name_of(sv["id"]) for sv in plan["stop"])
                return self.confirm("Stop servers to start it?", [
                    f"Starting {self.name_of(wz.m['id'])} stops {names} first (they use its cards or its port).",
                    X.plan_words(plan)], [("go", "Stop them and go", "warn")],
                    lambda: self.run_finish(wz, [sv["pid"] for sv in plan["stop"]]))
            allow = []
        self.run_finish(wz, allow)

    def run_finish(self, wz, allow) -> None:
        X, f = self.X, wz.f
        e, t, m0 = wz.e, wz.t, wz.m
        settings, preset = wz.settings(), wz.settings(for_preset=True)
        name = f["name"] if f["save"] else None
        images, unc, had = f["images"], f["uncensored"], wz.had_images
        start = f["start"]

        def job(say, progress):
            m = m0
            if m is None:
                mid = X.fetch(e, t, say=say, progress=progress)
                if not mid:
                    return ("err", f"{t['label']} was not installed: see the Log (starting again resumes the download)")
                m = next((x for x in X.models() if x["id"] == mid and not x.get("error")), None)
                if m is None:
                    return ("err", f"configs/{mid}.json was not written")
            progress("writing the settings")
            try:
                X.apply_settings(m, {**settings, "model": m["id"]}, say=say, progress=progress)
            except (ValueError, OSError) as ex:
                return ("err", f"settings not saved: {ex}")
            if images and not had:
                if not X.images_on(m, images, unc, say=say, progress=progress):
                    return ("err", "image generation was not added: see the Log")
            elif not images and had:
                X.images_off(m)
            if name:
                try:
                    X.save_preset(name, {**preset, "model": m["id"]})
                except (ValueError, OSError) as ex:
                    return ("err", f"preset not saved: {ex}")
            if not start:
                return ("done", m, None)
            plan = X.start_plan(m)
            if plan.get("error"):
                return ("err", f"set up, but not started: {plan['error']}")
            if plan["stop"] and (allow is None or any(sv["pid"] not in allow for sv in plan["stop"])):
                return ("confirm", m, plan)
            progress(f"starting {self.name_of(m['id'])} (loading takes a few minutes)")
            ok = X.start(m, [sv["pid"] for sv in plan["stop"]], say=say)
            return ("done", m, ok)

        def then(res):
            self.live.kick.set()
            if not res:
                return
            if res[0] == "err":
                if self.wizard is wz:
                    wz.err = res[1]
                self.jobs.say("! " + res[1])
            elif res[0] == "confirm":
                _k, m, plan = res
                self.wizard = None
                names = ", ".join(self.name_of(sv["id"]) for sv in plan["stop"])
                self.confirm(f"Start {self.name_of(m['id'])}?",
                             [f"It is installed. Starting it stops {names} first.", X.plan_words(plan)],
                             [("go", "Stop them and start", "warn")],
                             lambda: self.do_start(m, [sv["pid"] for sv in plan["stop"]]))
            else:
                _k, m, ok = res
                if self.wizard is wz:
                    self.wizard = None
                bits = [f"{self.name_of(m['id'])} set up"] + ([f"preset {name} saved"] if name else []) + \
                    (["started" if ok else "did not start (see the Log)"] if start else [])
                self.jobs.note(", ".join(bits), "ok" if ok is not False else "warn")
                self.section, self.focus = ("running" if start and ok else "installed"), "main"

        label = (f"installing {t['label']}" if m0 is None else f"setting up {m0['id']}")
        if not self.jobs.run(label, job, then):
            wz.err = "another job is running"
        else:
            wz.err = ""
            self.jobs.note(f"{label}: follow it here or in the Log", "text")

    def ask_leave(self) -> None:
        self.confirm("Leave the setup?", ["Nothing has been written yet; the choices made here are dropped."],
                     [("leave", "Leave", "warn")], self.close_wizard)

    def close_wizard(self) -> None:
        self.wizard = None

    # -------------------------------------------------------------------------------------------- actions
    def name_of(self, mid) -> str:
        """What a person reads for a config id: its alias and model name (xeway's model_label)."""
        return self.X.model_label(self.model_by_id(mid), mid)[0]

    def installed_groups(self):
        """The Installed list: one entry a model file (xeway's model_groups), worked out once per poll."""
        ms = self.live_view["models"]
        if getattr(self, "_groups_of", None) is not ms:
            self._groups_of, self._groups = ms, self.X.model_groups(ms)
        return self._groups

    def model_by_id(self, mid):
        return next((m for m in self.live_view["models"] if m["id"] == mid and not m.get("error")), None)

    def ask_start(self, m) -> None:
        try:
            plan = self.X.start_plan(m)
        except Exception as ex:
            self.jobs.say(f"! {ex}")
            return
        if plan.get("error"):
            self.jobs.say(f"! not starting {self.name_of(m['id'])}: {plan['error']}")
            return
        lines = [self.X.plan_words(plan), "Loading takes a few minutes; the status line follows it."]
        if plan["stop"]:
            self.confirm(f"Start {self.name_of(m['id'])}?", lines, [("go", "Stop them and start", "warn")],
                         lambda: self.do_start(m, [sv["pid"] for sv in plan["stop"]]))
        else:
            self.confirm(f"Start {self.name_of(m['id'])}?", lines, [("go", "Start", "ok")],
                         lambda: self.do_start(m, []))

    def start_preset(self, p, m) -> None:
        X = self.X
        try:
            plan = X.start_plan(X.previewed(m, p))
        except (ValueError, OSError) as ex:
            self.jobs.say(f"! preset {p['name']}: {ex}")
            return
        if plan.get("error"):
            self.jobs.say(f"! preset {p['name']}: {plan['error']}")
            return
        allow = [sv["pid"] for sv in plan["stop"]]

        def job(say, progress):
            X.apply_settings(m, p, say=say, progress=progress)
            progress(f"starting {self.name_of(m['id'])} (loading takes a few minutes)")
            return X.start(m, allow, say=say)
        self.confirm(f"Start the preset {p['name']}?", [X.preset_line(p), X.plan_words(plan)],
                     [("go", "Stop them and start" if allow else "Start", "warn" if allow else "ok")],
                     lambda: self.jobs.run(f"starting preset {p['name']}", job, self.after_start(m)))

    def after_start(self, m):
        def then(ok):
            self.live.kick.set()
            if ok:
                self.jobs.note(f"{self.name_of(m['id'])} is running", "ok")
                self.section, self.focus = "running", "main"
            elif ok is not None:
                self.jobs.say(f"! {self.name_of(m['id'])} did not start: see the Log")
        return then

    def do_start(self, m, allow) -> None:
        X = self.X
        if not self.jobs.run(f"starting {self.name_of(m['id'])}", lambda say, progress: X.start(m, allow, say=say),
                             self.after_start(m)):
            self.jobs.say("! another job is running")

    def do_stop(self, sv) -> None:
        X = self.X

        def then(ok):
            self.live.kick.set()
            name = self.name_of(sv["id"])
            self.jobs.note(f"{name} stopped", "ok") if ok else self.jobs.say(f"! {name} did not stop")
        if not self.jobs.run(f"stopping {self.name_of(sv['id'])}", lambda say, progress: X.stop(sv, say=say), then):
            self.jobs.say("! another job is running")

    def do_quick(self, fn, msg) -> None:
        try:
            fn()
            self.jobs.note(msg, "ok")
        except (ValueError, OSError) as ex:
            self.jobs.say(f"! {ex}")
        self.live.kick.set()
        self.live._slow = 0

    def ask_install(self, e, t) -> None:
        X = self.X
        if t.get("config"):
            self.jobs.note(f"{t['label']} is installed already (configs/{t['config']}.json): Enter sets it up", "text")
            return
        try:
            free = X.disk_free(Path(t["dir"])) / 1e9
        except Exception:
            free = 0
        ft = self.fit_of(e, t)
        lines = [f"{t['download'] / 1e9:.1f} GB from huggingface.co/{e['repo']}, every file checked against the Hub, "
                 f"then packed for the engine and given a config. {free:.0f} GB free on that disk.",
                 f"{self.g.ok if ft['style'] == 'ok' else self.g.warn} {ft['words']}.",
                 f"License: {e.get('license') or 'see the repository'}. Nothing starts afterwards."]

        def job(say, progress):
            return X.fetch(e, t, say=say, progress=progress)

        def then(mid):
            self.cat.quants(e, reload=True)
            self._fit_cache.clear()
            self.live._slow = 0
            self.live.kick.set()
            if mid:
                self.jobs.note(f"{t['label']} installed as configs/{mid}.json", "ok")
            else:
                self.jobs.say(f"! {t['label']} was not installed: see the Log (installing again resumes)")
        self.confirm(f"Install {model_label(e)} {t['label']}?", lines, [("go", "Download and install", "ok")],
                     lambda: self.jobs.run(f"installing {t['label']}", job, then) or
                     self.jobs.say("! another job is running"))

    def ask_remove(self, m, layouts=()) -> None:
        """Remove an installed model: its config and its other layouts' configs (and the presets of each); with the
        files, the folders no other config uses."""
        X = self.X
        group = [m, *layouts]
        ids = {x["id"] for x in group}
        label = m["id"] if m.get("error") else X.model_label(m)[0]
        if any(sn["running"]["id"] in ids for sn in self.live_view["snaps"]):
            self.jobs.say(f"! {label} is running: stop it first (s)")
            return
        try:
            plan = X.removal_plan(m, ids - {m["id"]}) if not m.get("error") else \
                {"bytes": 0, "presets": [], "files": [], "kept": []}
            presets = list(plan["presets"])
            for x in layouts:
                presets += X.removal_plan(x)["presets"]
        except Exception as ex:
            self.jobs.say(f"! {ex}")
            return
        n = len(group)
        lines = [f"Its config{'s' if n > 1 else ''} ({n}) {'are' if n > 1 else 'is'} removed (a copy is kept)."]
        if presets:
            lines.append(f"Presets that use it go too: {', '.join(presets)}.")
        if plan["files"]:
            lines.append(f"With the files: {len(plan['files'])} folder(s), {plan['bytes'] / 1e9:.1f} GB, that no other "
                         "config uses.")
        if plan.get("kept"):
            lines.append(f"Kept (used by other configs): {len(plan['kept'])} folder(s).")
        buttons = [("cfg", "Remove config" + ("s" if n > 1 else ""), "warn")]
        if plan["files"]:
            buttons.append(("all", f"Remove + files ({plan['bytes'] / 1e9:.0f} GB)", "bad"))

        def go(which):
            def job(say, progress):
                for x in layouts:
                    if not X.remove_model(x, False, say=say):
                        return False
                return X.remove_model(m, which == "all", say=say, besides=frozenset(ids - {m["id"]}))

            def then(ok):
                self.live._slow = 0
                self.live.kick.set()
                self.jobs.note(f"{label} removed", "ok") if ok else self.jobs.say(f"! {label} was not removed")
            self.jobs.run(f"removing {label}", job, then)
        self.confirm(f"Remove {label}?", lines, buttons, go, pass_key=True)

    def ask_quit(self) -> None:
        label, _p, _s = self.jobs.state()
        if label and self.overlay is None:
            self.confirm("Quit while a job runs?", [f"'{label}' is still running and stops with XeWay.",
                                                     "A download resumes when it is started again. Servers keep "
                                                     "running either way."],
                         [("quit", "Quit", "bad")], self.set_quit)
        else:
            self.quit = True

    def set_quit(self) -> None:
        self.quit = True

    # -------------------------------------------------------------------------------------------- overlays
    def confirm(self, title, lines, buttons, on_yes, pass_key=False) -> None:
        """A dialog: Cancel first and chosen by default, then the buttons [(key, label, style)]."""
        self.overlay = {"kind": "confirm", "title": title, "lines": lines,
                        "buttons": [("cancel", "Cancel", "text")] + list(buttons), "sel": 0, "on_yes": on_yes,
                        "pass_key": pass_key}

    def ask_input(self, title, prompt, default, fn, done_msg) -> None:
        self.overlay = {"kind": "input", "title": title, "prompt": prompt, "buf": default, "fn": fn,
                        "done": done_msg, "err": ""}

    def key_overlay(self, k) -> None:
        ov = self.overlay
        if ov["kind"] == "help":
            if k in (27, ord("?"), ord("q"), 10, 13):
                self.overlay = None
            return
        if ov["kind"] == "confirm":
            n = len(ov["buttons"])
            if k == 27:
                self.overlay = None
            elif k in (260, 353, ord("h")):
                ov["sel"] = (ov["sel"] - 1) % n
            elif k in (261, 9, ord("l")):
                ov["sel"] = (ov["sel"] + 1) % n
            elif k in (10, 13):
                key = ov["buttons"][ov["sel"]][0]
                self.overlay = None
                if key != "cancel":
                    ov["on_yes"](key) if ov["pass_key"] else ov["on_yes"]()
            return
        if ov["kind"] == "input":
            if k == 27:
                self.overlay = None
            elif k in (10, 13):
                try:
                    ov["fn"](ov["buf"].strip())
                except (ValueError, OSError) as ex:
                    ov["err"] = str(ex)
                    return
                self.overlay = None
                self.jobs.note(ov["done"].format(ov["buf"].strip()), "ok")
                self.live._slow = 0
                self.live.kick.set()
            elif k in (263, 127, 8):
                ov["buf"] = ov["buf"][:-1]
            elif k == 21:
                ov["buf"] = ""
            elif 32 <= k < 127 and len(ov["buf"]) < 48:
                ov["buf"] += chr(k)


def model_label(e) -> str:
    return V.model_name(e)


# ------------------------------------------------------------------------------------------------ the terminal
def run(X) -> int:
    import curses
    if not os.isatty(0) or not os.isatty(1):
        print("xeway: the TUI needs a terminal (try: xeway status)")
        return 2
    if os.environ.get("TERM", "") in ("", "dumb", "unknown"):
        print(f"xeway: this terminal (TERM={os.environ.get('TERM', '')!r}) cannot draw the TUI; "
              "xeway status and xeway help work anywhere")
        return 2
    os.environ.setdefault("ESCDELAY", "25")
    app = App(X, Glyphs(utf8_wanted()))
    app.live.start()

    def on_term(*_a):
        raise KeyboardInterrupt
    old = signal.signal(signal.SIGTERM, on_term)

    def main(scr) -> None:
        try:
            curses.curs_set(0)
        except curses.error:                         # a terminal that cannot hide its cursor (TERM=dumb)
            pass
        scr.keypad(True)
        scr.timeout(250)
        attrs = curses_attrs(curses, color_wanted())
        last = None
        while not app.quit:
            app.tick()
            h, w = scr.getmaxyx()
            app.page = max(5, h - 12)
            now = (app.layout(), h, w)
            if now != last:
                scr.clear()                          # a full repaint on the next refresh
                last = now
            else:
                scr.erase()
            V.draw(app, Canvas(scr, attrs, app.g))
            scr.noutrefresh()
            curses.doupdate()
            try:
                k = scr.getch()
            except KeyboardInterrupt:
                k = 3
            if k == -1:
                continue
            if k == curses.KEY_RESIZE:
                curses.update_lines_cols()
                continue
            if k == 12:                                  # Ctrl-L: repaint everything
                last = None
                continue
            try:
                app.key(k)
            except KeyboardInterrupt:
                app.ask_quit()
            except Exception as ex:                  # a bug must not leave the terminal broken: say it, carry on
                app.jobs.say(f"! {type(ex).__name__}: {ex}")
    try:
        curses.wrapper(main)                         # restores the terminal on every exit, an exception too
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, old)
        app.live.stop_ev.set()
    label, _p, _s = app.jobs.state()
    if label:
        print(f"xeway: '{label}' was stopped with the TUI; starting it again resumes it")
    return 0
