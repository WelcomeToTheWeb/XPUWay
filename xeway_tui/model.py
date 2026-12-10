"""The TUI's state, apart from drawing: what runs (polled in a thread, with history for the sparklines), the catalog and
whether each quant fits, one background job at a time, and the setup wizard.  `X` is the xeway module (its functions
do the real work), passed in so the tests can hand over a fake."""
import collections
import threading
import time

HIST = 120                    # samples kept per series (2 s apart: 4 minutes)
GiB = 2 ** 30


# ---------------------------------------------------------------------------------------------------- live state
class Live:
    """What runs, polled every 2 s in a thread: servers and their status/metrics, the cards, models and presets."""

    def __init__(self, X, period: float = 2.0):
        self.X, self.period = X, period
        self.lock = threading.Lock()
        self.snaps: list = []
        self.metrics: dict = {}          # port -> /metrics
        self.cards: list = []
        self.source = ""
        self.models: list = []
        self.presets: list = []
        self.hist = collections.defaultdict(lambda: collections.deque(maxlen=HIST))
        self.updated = 0.0
        self.error = ""
        self.loaded = False
        self.kick = threading.Event()
        self.stop_ev = threading.Event()
        self._slow = 0.0
        self.router = {"on": False, "words": "router off", "port": 0}

    def start(self) -> None:
        threading.Thread(target=self._loop, daemon=True, name="xeway-live").start()

    def _loop(self) -> None:
        while not self.stop_ev.is_set():
            self.poll()
            self.kick.wait(self.period)
            self.kick.clear()

    def poll(self) -> None:
        X = self.X
        try:
            snaps = X.snapshots()
            source, cards = X.xpus(X.stages_of(snaps))
            mets = {}
            for sn in snaps:
                r = sn["running"]
                code, met = X.http_json("/metrics", r["port"], key=X.server_key(r))
                mets[r["port"]] = met if code == 200 and isinstance(met, dict) else {}
            now = time.time()
            slow = now - self._slow > 6 or not self.loaded
            models = X.models() if slow else None
            presets = X.presets() if slow else None
            rs = X.router_settings()
            router = {"on": rs["on"], "port": rs["port"], "words": X.router_words(),
                      "running": X.router_proc() is not None}
            with self.lock:
                self.snaps, self.metrics, self.cards, self.source = snaps, mets, cards, source
                self.router = router
                if slow:
                    self.models, self.presets, self._slow = models, presets, now
                for c in cards:
                    k = c.get("pci", "?")
                    self.hist[("busy", k)].append(c.get("busy"))
                    self.hist[("power", k)].append(c.get("power"))
                    self.hist[("temp", k)].append(c.get("temp"))
                    mt, mu = c.get("mem_total"), c.get("mem_used")
                    self.hist[("mem", k)].append(mu / mt if isinstance(mt, (int, float)) and mt and
                                                 isinstance(mu, (int, float)) else None)
                for sn in snaps:
                    live_ = (mets.get(sn["running"]["port"]) or {}).get("live") or {}
                    tok = live_.get("tok_s") if live_.get("state") not in (None, "idle") else 0
                    self.hist[("tok", sn["running"]["id"])].append(tok if isinstance(tok, (int, float)) else 0)
                self.updated, self.error, self.loaded = now, "", True
        except Exception as e:                       # shown in the header; the old data stays
            with self.lock:
                self.error, self.loaded = f"{type(e).__name__}: {e}", True

    def view(self) -> dict:
        with self.lock:
            return {"snaps": list(self.snaps), "metrics": dict(self.metrics), "cards": list(self.cards),
                    "source": self.source, "models": list(self.models), "presets": list(self.presets),
                    "updated": self.updated, "error": self.error, "loaded": self.loaded, "router": dict(self.router)}

    def series(self, kind: str, key: str) -> list:
        with self.lock:
            return list(self.hist[(kind, key)])


# ---------------------------------------------------------------------------------------------------- jobs
class Jobs:
    """One long job at a time (download, start, stop, ...), in a thread, with a progress line.  Messages go to the
    activity log; `then(result)` runs on the UI thread when the job ends (app.tick calls finish())."""

    def __init__(self):
        self.lock = threading.Lock()
        self.label = ""
        self.progress = ""
        self.started = 0.0
        self.done: list = []                          # (then, result) waiting for the UI thread
        self.log: collections.deque = collections.deque(maxlen=500)
        self.toast = ("", "text", 0.0)

    @property
    def busy(self) -> bool:
        with self.lock:
            return bool(self.label)

    def say(self, msg: str) -> None:
        msg = str(msg).rstrip()
        if not msg:
            return
        style = "bad" if msg.startswith("!") else "text"
        with self.lock:
            self.log.append((time.strftime("%H:%M:%S"), msg))
            self.toast = (msg.lstrip("! "), style, time.time())

    def note(self, msg: str, style: str = "ok") -> None:
        with self.lock:
            self.log.append((time.strftime("%H:%M:%S"), msg))
            self.toast = (msg, style, time.time())

    def run(self, label: str, fn, then=None) -> bool:
        """fn(say, progress) in a thread.  False when another job is running."""
        with self.lock:
            if self.label:
                return False
            self.label, self.progress, self.started = label, "", time.time()

        def go():
            try:
                res = fn(self.say, self._progress)
            except Exception as e:                   # a job's failure is a message, never a crash
                self.say(f"! {label}: {type(e).__name__}: {e}")
                res = None
            with self.lock:
                self.label, self.progress = "", ""
                self.done.append((then, res))
        threading.Thread(target=go, daemon=True, name="xeway-job").start()
        return True

    def _progress(self, msg) -> None:
        with self.lock:
            self.progress = str(msg).strip()[-160:]

    def finish(self) -> None:
        with self.lock:
            done, self.done = self.done, []
        for then, res in done:
            if then:
                then(res)

    def state(self) -> tuple[str, str, float]:
        with self.lock:
            return self.label, self.progress, self.started


# ---------------------------------------------------------------------------------------------------- catalog
class Catalog:
    """Families > models > quants.  The quant lists come from Hugging Face (hf_sizes; xeway keeps them 10 minutes),
    each in a thread of its own so browsing never waits."""

    def __init__(self, X):
        self.X = X
        self.lock = threading.Lock()
        self.sizes: dict = {}         # family -> {"state": loading|ok|error, "sizes": [...], "err": ""}

    def groups(self) -> list[tuple[str, str, str]]:
        return list(self.X.GROUPS)

    def models(self, group: str) -> list[dict]:
        return list(self.X.variants(group))

    def quants(self, e: dict, refresh: bool = False, reload: bool = False) -> dict:
        """The quants of model `e` as known now (loading in a thread the first time).  refresh: ask the Hub again;
        reload: look again at what is on this disk."""
        with self.lock:
            got = self.sizes.get(e["family"])
            if got and (got["state"] == "loading" or not (refresh or reload)):
                return got
            self.sizes[e["family"]] = got = {"state": "loading", "sizes": (got or {}).get("sizes") or [], "err": ""}

        def load():
            try:
                s = self.X.hf_sizes(e, refresh)
                res = {"state": "ok", "sizes": s, "err": ""}
            except Exception as ex:
                res = {"state": "error", "sizes": [], "err": f"Hugging Face: {ex}"}
            with self.lock:
                self.sizes[e["family"]] = res
        threading.Thread(target=load, daemon=True, name="xeway-hf").start()
        return got

    def peek(self, e: dict) -> dict | None:
        with self.lock:
            return self.sizes.get(e["family"])


def features(X, e: dict) -> list[tuple[str, bool]]:
    """What a model offers: (name, yes)."""
    img = X.images_supported(None, e) == "" if hasattr(X, "images_supported") else False
    return [("Vision", bool(e.get("vision"))), ("Video", bool(e.get("vision")) and e.get("arch") == "qwen"),
            ("Image gen", img), ("MTP drafts", e.get("arch") in ("qwen", "qwen35moe", "hy4")),
            ("Batching", (e.get("max_par") or 16) > 1)]


def card_counts(X, e: dict, n_cards: int) -> list[int]:
    """The card counts a family can run on, before a config exists: Flash-Next, Qwen4-35B-A3B and the plain engine's
    GGUF (Qwen3.6-35B-A3B) one card or a layer split over any two or more; Hy4 two or more (its split); others one."""
    if n_cards <= 1:
        return [1] if e.get("arch") != "hy4" else []
    if e.get("arch") == "hy4":
        return list(range(2, n_cards + 1))
    if e.get("arch") == "qwen" or (e.get("plain") and e.get("kind") == "gguf"):
        return list(range(1, n_cards + 1))
    return [1]


def need_of(e: dict, t: dict) -> dict:
    """What quant `t` of model `e` needs on this host: its bytes and the family's KV figures."""
    return {"family": e, "resident": t.get("resident", 0), "download": t.get("download", 0), "conv_cache": 0}


def quant_fit(X, e: dict, t: dict, host: dict) -> dict:
    """Whether quant `t` fits this host, and how best: {"sym", "style", "short", "words", "gpus", "ctx", "par"}.
    GPU before RAM, whatever the machine: tried on 1 card, 2, ... up to every card; the fewest cards that hold it all
    in VRAM win (the others stay free), else the count that leaves the least of it in RAM (every card, as a rule)."""

    need = need_of(e, t)
    counts = card_counts(X, e, host.get("cards", 0))
    if not counts:
        return {"sym": "no", "style": "bad", "short": "needs 2 cards", "words": f"{e['title']} needs two cards",
                "gpus": 0, "ctx": 0, "par": 0}
    best = None
    for n in counts:
        h = X.host_for(host, 1) if n == 1 else {**X.host_for(host, n), "split": True}   # more cards: a layer split
        try:
            ctx, par = X.recommend(need, h)
            ft = X.fit(need, h, ctx, par)
        except Exception as ex:                       # odd figures: say so rather than guess
            return {"sym": "warn", "style": "warn", "short": "unknown", "words": str(ex), "gpus": n, "ctx": 0, "par": 0}
        ok = ft["fits"] if n == 1 else ft["tier"] < 2
        cand = {"n": n, "ctx": ctx, "par": par, "ft": ft, "ok": ok and ft["tier"] < 3}
        # all in VRAM: the fewest cards (tried first); with part in RAM: the count with the least in RAM, so a quant
        # that spills 3 GiB on two cards is not shown as one card with 30 GiB in RAM (Unsloth UD Q3_K_XL, 12-04)
        better = best is None or not best["ok"] or cand["ft"]["tier"] < best["ft"]["tier"] or (
            cand["ft"]["tier"] == best["ft"]["tier"] > 0 and cand["ft"].get("over", 0) < best["ft"].get("over", 0))
        if cand["ok"] and better:
            best = cand
            if ft["tier"] == 0:
                break
        elif best is None:
            best = cand
    ft, n = best["ft"], best["n"]
    where = "1 card" if n == 1 else f"{n} cards"
    alt = ""
    if n > 1 and 1 in counts and best["ok"]:
        try:
            h1 = X.host_for(host, 1)
            c1, p1 = X.recommend(need, h1)
            f1 = X.fit(need, h1, c1, p1)
            if f1["fits"] and f1["tier"] < 3:
                alt = (f"; also on 1 card ({X.fmt_ctx(c1)} x {p1} chat{'s' if p1 != 1 else ''}" +
                       (", part in RAM)" if f1["tier"] else ")"))
        except Exception:
            pass
    if not best["ok"]:
        more = [c for c in [2] if c not in counts and host.get("cards", 0) < 2]
        return {"sym": "no", "style": "bad", "short": "too big" if not more else "needs 2 cards",
                "words": f"does not fit: {ft['words']}", "gpus": n, "ctx": best["ctx"], "par": best["par"]}
    ctxw = X.fmt_ctx(best["ctx"])
    if ft["tier"] == 0:
        return {"sym": "ok", "style": "ok", "short": where,
                "words": f"fits on {where}, all in VRAM: {ctxw} context x {best['par']} chat{'s' if best['par'] != 1 else ''}{alt}",
                "gpus": n, "ctx": best["ctx"], "par": best["par"]}
    return {"sym": "part", "style": "warn", "short": f"{where}+RAM",
            "words": f"runs on {where} with part in RAM ({ft['words']}): {ctxw} context x {best['par']} chat{'s' if best['par'] != 1 else ''}{alt}",
            "gpus": n, "ctx": best["ctx"], "par": best["par"]}


def installed_state(t: dict) -> tuple[str, str]:
    if t.get("config"):
        return "installed", "ok"
    if t.get("installed"):
        return "downloaded, not set up", "warn"
    return "not downloaded", "mute"


# ---------------------------------------------------------------------------------------------------- wizard
IMAGE_GB = {"Q8_0": 20, "Q6_K": 16, "Q4_K_M": 12}     # Qwen-Image-2.1-Turbo's download, about, per quant
STEPS = ["family", "model", "quant", "cards", "params", "options", "vision", "images", "access", "finish"]
STEP_TITLE = {"family": "Family", "model": "Model", "quant": "Quant", "cards": "Cards", "params": "Parameters",
              "options": "Engine options",
              "vision": "Vision", "images": "Image gen", "access": "Access", "finish": "Finish"}


class Wizard:
    """The setup, one step at a time.  Nothing is written until Finish: a quant that is not here is downloaded then,
    and the settings go into its config, a preset if asked, then it starts if asked."""

    def __init__(self, X, catalog: Catalog, host: dict, cards: list[tuple[str, str]], snaps: list,
                 model: dict | None = None, preset: dict | None = None):
        self.X, self.cat, self.host, self.cards, self.snaps = X, catalog, host, cards, snaps
        self.step = 0
        self.idx = 0                    # the row under the cursor in the current step
        self.err = ""
        self._disk = None               # (key, time, X.disk_need) - Wizard.disk keeps it a few seconds
        self.edit = None                # (field, buffer) while a text field is typed
        self.gi = self.vi = self.ti = 0
        self.e: dict | None = None
        self.t: dict | None = None
        self.m: dict | None = model if model and not model.get("error") else None
        self.preset_name = (preset or {}).get("name")
        self.f: dict = {"ctx": 131072, "par": 2, "gpus": 1, "card": cards[0][0] if cards else None, "kv": None,
                        "layout": "one", "split_at": None, "helper_mib": getattr(X, "HELPER_MIB", 4000), "cards": None,
                        "shared": False,
                        "ple": None, "extra": "", "options": {},
                        "vision": "off", "video": dict(getattr(X, "VIDEO_DEFAULT", {})),
                        "images": None, "uncensored": True, "port": str(self.free_port()), "network": False,
                        "api_key": False, "key": "", "aliases": "", "save": True,
                        "name": self.preset_name or "", "start": True}
        self.had_images = False
        if self.m is not None:
            self.take_model(self.m, preset)
            self.step = STEPS.index("finish" if preset else "cards")

    # -- where we are
    @property
    def name(self) -> str:
        return STEPS[self.step]

    def skipped(self, step: str) -> str:
        """Why a step does not apply to this model ("" when it does)."""
        e = self.e
        if e is None:
            return ""
        if step == "vision" and not e.get("vision"):
            return "this model reads no pictures"
        if step == "vision" and self.m is not None:
            modes, why = self.X.vision_modes(self.m["cfg"])
            if modes == ["off"]:
                return why
        if step == "images":
            why = self.X.images_supported(self.m["cfg"] if self.m else None, e)
            return why
        if step == "options":
            if not hasattr(self.X, "engine_options"):
                return "this XeWay has no engine options"
            if self.m is None:
                return "set once it is installed (Installed, e): they depend on its engine"
            if not self.options():
                return "its engine has none to set here"
        return ""

    def options(self) -> list[dict]:
        """The engine options this model is offered (ENGINE_OPTIONS that apply to its config)."""
        return self.X.engine_options(self.m["cfg"]) if self.m is not None and hasattr(self.X, "engine_options") else []

    def summary(self, step: str) -> str:
        """The choice a done step shows in the checklist."""
        f, X = self.f, self.X
        if step == "family":
            return dict((g, t) for g, t, _ in self.cat.groups()).get(self.e["group"], "") if self.e else ""
        if step == "model":
            return self.e["title"] if self.e else ""
        if step == "quant":
            return self.t["label"] if self.t else (self.quant_label() if self.m else "")
        if step == "cards":
            if f["layout"] in ("replicas", "helper", "tensor") or (f["layout"] == "split" and f["gpus"] > 1):
                return getattr(X, "LAYOUT_WORDS", {}).get(f["layout"], f["layout"]) + \
                    (f", {len(f['cards'])} cards" if f.get("cards") and len(self.cards) > 2 else "")
            return X.card_name(f["card"]) if f["gpus"] == 1 and f["card"] else f"{f['gpus']} cards"
        if step == "params":
            return f"{X.fmt_ctx(f['ctx'])} x {f['par']}"
        if step == "options":
            n = sum(1 for o in self.options() if f["options"].get(o["key"], o["current"]) != o["current"])
            return f"{n} changed" if n else "as they are"
        if step == "vision":
            return f["vision"]
        if step == "images":
            return f["images"] or "off"
        if step == "access":
            return f"{'network' if f['network'] else 'local'} :{f['port']}" + (" key" if f["api_key"] else "")
        return ""

    def go(self, d: int) -> None:
        """Next (+1) or back (-1), past the steps that do not apply."""
        s = self.step + d
        while 0 <= s < len(STEPS) and self.skipped(STEPS[s]):
            s += d
        if 0 <= s < len(STEPS):
            self.step, self.idx, self.err, self.edit = s, 0, "", None

    def goto(self, step: str) -> None:
        self.step, self.idx, self.err, self.edit = STEPS.index(step), 0, "", None

    def where(self) -> str:
        """The choices so far, as a breadcrumb."""
        bits = []
        if self.e is not None:
            bits.append(self.e["title"])
        if self.t is not None:
            bits.append(self.t["label"])
        elif self.m is not None:
            bits.append(self.quant_label())
        return " > ".join(b for b in bits if b)

    def quant_label(self) -> str:
        """The quant of the installed model being set up (UD-IQ3_XXS), its config id when the name gives none."""
        q = self.X.quant_of(self.m) if hasattr(self.X, "quant_of") else ""
        return q or self.m["id"]

    # -- choices
    def take_group(self, gi: int) -> None:
        if gi != self.gi or self.e is None:
            self.e = self.t = self.m = None
            self.vi = self.ti = 0
        self.gi = gi
        self.go(1)

    def take_model_variant(self, vi: int) -> None:
        group = self.cat.groups()[self.gi][0]
        e = self.cat.models(group)[vi]
        if self.e is None or e["family"] != self.e["family"]:
            self.t, self.m, self.ti = None, None, 0
        self.vi, self.e = vi, e
        self.cat.quants(e)
        self.go(1)

    def default_name(self, mid: str) -> None:
        if not self.f["name"] and mid:
            self.f["name"] = mid.replace("xeway-", "").replace("xemaya-", "")[:48]

    def take_quant(self, t: dict) -> None:
        X = self.X
        self.t = t
        self.default_name(t.get("id", ""))
        m = next((x for x in X.models() if x["id"] == t.get("config") and not x.get("error")), None) \
            if t.get("config") else None
        if m is not None:
            self.take_model(m)
        else:
            self.m = None
            fit = quant_fit(X, self.e, t, self.host)
            counts = card_counts(X, self.e, len(self.cards))
            self.f["gpus"] = fit["gpus"] if fit["gpus"] in counts else (counts[0] if counts else 1)
            self.f["ctx"], self.f["par"] = (fit["ctx"], fit["par"]) if fit["ctx"] else (32768, 1)
            self.f["card"] = self.best_card()
            self.f["layout"] = "split" if self.f["gpus"] > 1 else "one"
            self.f["cards"] = self.pick(self.f["gpus"]) if self.f["gpus"] > 1 else None
            self.f["split_at"] = None
            self.f["vision"] = "images" if self.e.get("vision") else "off"
            self.f["images"] = None
            self.had_images = False
        self.go(1)

    def take_model(self, m: dict, p: dict | None = None) -> None:
        """Fields from an installed model's config, or from a preset of it."""
        X = self.X
        cfg = m["cfg"]
        p = p or X.preset_of(m)
        self.m = m
        self.default_name(m["id"])
        e = X.family_of(m)
        if e is not None:
            self.e = e
            groups = [g for g, _t, _n in self.cat.groups()]
            self.gi = groups.index(e["group"]) if e.get("group") in groups else 0
            vs = self.cat.models(e["group"]) if e.get("group") in groups else []
            self.vi = next((i for i, v in enumerate(vs) if v["family"] == e["family"]), 0)
        modes = X.vision_modes(cfg)[0]
        vo = dict(getattr(X, "VIDEO_DEFAULT", {}))
        vo.update({k: v for k, v in (p.get("video") or {}).items() if k in vo})
        key = X.config_key({"api_key": cfg.get("api_key")}) if cfg.get("api_key") else ""
        self.f.update({
            "ctx": int(p.get("context") or X.ctx_of(cfg)), "par": int(p.get("concurrency") or X.par_of(cfg)),
            "gpus": p.get("gpus") or X.gpus_of(cfg), "card": p.get("card") or X.one_card_of(cfg) or
            next(iter(X.cards_of(cfg)), None), "vision": p.get("vision") if p.get("vision") in modes else
            X.vision_mode(cfg) if X.vision_mode(cfg) in modes else "off", "video": vo,
            "port": str(p.get("port", X.port_of(cfg))), "network": bool(p.get("network", X.network_of(cfg))),
            "aliases": ", ".join(p.get("aliases") or cfg.get("aliases") or []),
            "api_key": bool(key), "key": key, "kv": X.arg_of(cfg, "--kv"),
            "extra": (cfg.get("xeway") or {}).get("extra_args", ""),
            "images": (cfg.get("images") or {}).get("quant") or ("Q8_0" if cfg.get("images") else None)})
        self.had_images = bool(cfg.get("images"))
        cur = {o["key"]: o["current"] for o in (X.engine_options(cfg) if hasattr(X, "engine_options") else [])}
        self.f["options"] = {**cur, **{k: v for k, v in (p.get("options") or {}).items() if k in cur}}
        lay = X.layout_of(cfg) if hasattr(X, "layout_of") else {"layout": "one", "split_at": None, "helper_mib": None}
        self.f["layout"] = p.get("layout") or lay["layout"]
        self.f["split_at"] = p.get("split_at") or lay["split_at"]
        self.f["helper_mib"] = p.get("helper_mib") or lay["helper_mib"] or getattr(X, "HELPER_MIB", 4000)
        self.f["shared"] = bool(p.get("shared", X.shared_on(cfg) if hasattr(X, "shared_on") else False))
        self.f["ple"] = p.get("ple") or (X.ple_mode(cfg) if hasattr(X, "ple_mode") else None)
        have = [c for c, _ in self.cards]
        own = [c for c in (p.get("cards") or lay.get("cards") or []) if c in have]
        if self.f["layout"] != "one" and len(own) > 1:
            self.f["cards"], self.f["gpus"] = own, len(own)
        elif self.f["layout"] in ("replicas", "helper"):
            self.f["gpus"] = 2 if self.f["layout"] == "helper" else len(self.cards)
            self.f["cards"] = self.pick(self.f["gpus"])
        elif self.f["gpus"] > 1:
            self.f["cards"] = own if len(own) == self.f["gpus"] else self.pick(self.f["gpus"])
        if self.f["gpus"] == 1 and not self.f["card"]:
            self.f["card"] = self.best_card()

    # -- helpers the steps use
    def free_port(self) -> int:
        X = self.X
        used = {sn["running"]["port"] for sn in self.snaps}
        p = X.DEFAULT_PORT
        while p in used:
            p += 1
        return p

    def busy(self) -> set:
        """The cards other servers use (the model being set up aside)."""
        return {c for sn in self.snaps for c in sn["running"]["cards"]
                if self.m is None or sn["running"]["id"] != self.m["id"]}

    def pick(self, n: int, first: str | None = None) -> list[str]:
        """`n` cards for a multi-card layout: `first` (or the model's own card), then free cards, then busy ones."""
        have = [c for c, _ in self.cards]
        first = first or (self.f.get("card") if self.f.get("card") in have else None)
        busy = self.busy()
        rest = [c for c in have if c != first]
        order = ([first] if first else []) + [c for c in rest if c not in busy] + [c for c in rest if c in busy]
        return order[:n]

    def best_card(self) -> str | None:
        """A card no server uses, else the first."""
        busy = {c for sn in self.snaps for c in sn["running"]["cards"]
                if self.m is None or sn["running"]["id"] != self.m["id"]}
        free = [p for p, _ in self.cards if p not in busy]
        return (free or [p for p, _ in self.cards] or [None])[0]

    def need(self) -> dict | None:
        """What the model needs here; image generation keeps VRAM of its own on the card."""
        if self.m is not None:
            try:
                need = self.X.model_need(self.m)
            except Exception:
                need = None
        else:
            need = need_of(self.e, self.t) if self.e and self.t else None
        if need is not None and self.f.get("images"):
            res = (getattr(self.X, "IMAGE_RESERVE_MIB", 5632) - 512) * 2 ** 20
            need = {**need, "reserve": max(need.get("reserve", 0), res)}
        return need

    def fit_ok(self, ft: dict | None) -> bool:
        """Whether a fit() result may be used: the KV fits, and on one card the whole of it fits."""
        return ft is None or (ft["tier"] < 3 and (ft.get("fits", True) or self.fit_gpus() != 1))

    def fit_gpus(self) -> int:
        """The cards one copy of the model has: a copy per card and the helper layout fit the model on one, the
        tensor layout on a pair (on four cards and more, each pair a copy)."""
        if self.f["layout"] == "tensor":
            return min(2, self.f["gpus"])
        return 1 if self.f["layout"] in ("replicas", "helper") else self.f["gpus"]

    def host_now(self) -> dict:
        n = self.fit_gpus()
        return self.X.host_for(self.host, 1) if n == 1 else {**self.X.host_for(self.host, n), "split": True}

    def layouts(self) -> list[str]:
        """The layouts on offer for this model here (xeway's layout_choices; before it is installed, the family's)."""
        X = self.X
        if len(self.cards) < 2 or not hasattr(X, "layout_choices"):
            return ["one"]
        if self.m is not None:
            return X.layout_choices(self.m)[0]
        e = self.e or {}
        if e.get("one_card") and e.get("arch") == "qwen":
            return list(X.LAYOUTS)
        return ["one", "split"] if 2 in card_counts(X, e, len(self.cards)) or len(self.cards) in \
            card_counts(X, e, len(self.cards)) else ["one"]

    def layers(self) -> int | None:
        if self.m is not None and hasattr(self.X, "model_layers"):
            return self.X.model_layers(self.m["cfg"])
        return None

    def card_options(self) -> list[dict]:
        """The Cards step's rows: each card alone, and all of them when the model can split."""
        X, need = self.X, self.need()
        if self.m is not None:
            counts, why = X.gpu_choices(self.m["cfg"], need, self.host)
        else:
            counts, why = card_counts(X, self.e, len(self.cards)), ""
        out = []
        by = collections.defaultdict(list)
        for sn in self.snaps:
            for c in sn["running"]["cards"]:
                by[c].append(sn["running"]["id"])
        label = lambda i: X.model_label(next((m for m in X.models() if m["id"] == i), None), i)[0]    # noqa: E731
        if 1 in counts:
            for pci, nm in self.cards:
                other = [i for i in by.get(pci, []) if self.m is None or i != self.m["id"]]
                out.append({"gpus": 1, "card": pci, "label": f"{X.card_name(pci)}  {nm}",
                            "note": f"used by {', '.join(map(label, other))} (it would stop)" if other else "free",
                            "style": "warn" if other else "ok"})
        lays = self.layouts()
        n = len(self.cards)
        multi = sorted({k for k in counts if k > 1} |
                       (set(range(2, n + 1)) if "split" in lays or "replicas" in lays else set()))

        def busy(cards):
            other = sorted({i for c in cards for i in by.get(c, []) if self.m is None or i != self.m["id"]})
            return {"note": f"stops {', '.join(map(label, other))}" if other else "free",
                    "style": "warn" if other else "ok"}

        def which(cards):
            return "All {} cards".format(n) if len(cards) == n else " + ".join(X.card_name(c) for c in cards)

        for k in multi:                        # every count from two cards up, the free cards taken first
            cards = self.f["cards"] if self.f.get("cards") and len(self.f["cards"]) == k else self.pick(k)
            if "replicas" in lays:
                out.append({"gpus": k, "card": None, "cards": cards, "layout": "replicas",
                            "label": f"{which(cards)}: a copy on each", **busy(cards)})
            if "split" in lays or any(c > 1 for c in counts):
                at = self.f.get("split_at") if self.f.get("cards") == cards else None
                out.append({"gpus": k, "card": None, "cards": cards, "layout": "split",
                            "label": f"{which(cards)}: one engine, layers split" + (f" at {at}" if at else ""),
                            **busy(cards)})
            if "tensor" in lays and k % 2 == 0:  # both cards every layer, each half of it (xeway's tensor layout);
                # on four cards and more a pair on each two, the pairs behind one server (not yet run on four cards)
                row = {"gpus": k, "card": None, "cards": cards, "layout": "tensor",
                       "label": f"{which(cards)}: " + ("one engine, tensor parallel" if k == 2 else
                                                       f"tensor parallel, {k // 2} pairs (untested on {k} cards)"),
                       **busy(cards)}
                miss = []
                if self.m is not None and hasattr(X, "tp_missing"):
                    try:
                        miss = X.tp_missing(self.m["cfg"])
                    except Exception as e:      # noqa: BLE001 - said on the row
                        miss = [str(e)]
                if miss and row["style"] == "ok":
                    row.update(note=f"first: xeway halves {self.m['id']}", style="warn")
                out.append(row)
        if "helper" in lays and n > 1:
            cards = sorted(self.pick(2), key=[c for c, _ in self.cards].index)
            out.append({"gpus": 2, "card": None, "cards": cards, "layout": "helper",
                        "label": f"{X.card_name(cards[0])} + a helper card {X.card_name(cards[1])} (extra expert cache)",
                        **busy(cards)})
        if not out:
            out.append({"gpus": 0, "card": None, "label": "no card can run it", "note": why or "", "style": "bad"})
        return out

    def fit_now(self) -> dict | None:
        need = self.need()
        if need is None or not self.f["gpus"]:
            return None
        try:
            return self.X.fit(need, self.host_now(), self.f["ctx"], self.f["par"])
        except Exception:
            return None

    def recommend_now(self) -> tuple[int, int]:
        need = self.need()
        if need is None:
            return self.f["ctx"], self.f["par"]
        return self.X.recommend(need, self.host_now())

    def contexts(self) -> list[int]:
        mx = (self.e or {}).get("max_ctx", 1048576)
        return [c for c in self.X.CONTEXTS if c <= mx]

    def concurrencies(self) -> list[int]:
        mx = (self.e or {}).get("max_par") or 16
        return [p for p in self.X.CONCURRENCY if p <= mx] or [1]

    def shared_ok(self) -> bool:
        """Whether the model's release has the shared pass (a layer split's setting)."""
        return self.m is not None and hasattr(self.X, "release_has") and self.X.release_has(self.m["cfg"], "shared-pass")

    def ple_choices(self) -> list:
        """Where the n-gram table is read from (disk, ram), for a model that has one; [] for the others."""
        modes = list(getattr(self.X, "PLE_MODES", ()))
        if self.m is not None:
            return modes if hasattr(self.X, "ple_mode") and self.X.ple_mode(self.m["cfg"]) else []
        return modes if (self.e or {}).get("ple") else []

    def kv_choices(self) -> list:
        """None keeps the config's (or the engine's) KV type."""
        if (self.e or {}).get("arch") not in ("qwen", "qwen35moe"):
            return [None]
        return [None] + list(getattr(self.X, "KV_TYPES", ()))

    def vision_choices(self) -> list[str]:
        if self.m is not None:
            return self.X.vision_modes(self.m["cfg"])[0]
        if not (self.e or {}).get("vision"):
            return ["off"]
        return ["off", "images", "video"] if self.e.get("arch") == "qwen" else ["off", "images"]

    def cycle(self, field: str, choices: list, d: int) -> None:
        cur = self.f[field]
        i = choices.index(cur) if cur in choices else 0
        self.f[field] = choices[(i + d) % len(choices)]

    def toggle_key(self) -> None:
        self.f["api_key"] = not self.f["api_key"]
        if self.f["api_key"] and not self.f["key"]:
            self.f["key"] = self.X.new_api_key()

    # -- checks and the result
    def disk(self) -> dict | None:
        """The disk a Finish that downloads needs (X.disk_need, with the pictures when they are added too), or None
        when nothing is downloaded.  Kept a few seconds: the summary is drawn often, the files are stat'ed each time."""
        X, f = self.X, self.f
        if self.m is not None or self.t is None or not hasattr(X, "disk_need"):
            return None
        extra = int(IMAGE_GB.get(f["images"], 20) * 1e9) if f["images"] and not self.had_images else 0
        key = (self.t.get("id"), extra)
        now = time.monotonic()
        if self._disk is not None and self._disk[0] == key and now - self._disk[1] < 5:
            return self._disk[2]
        try:
            need = X.disk_need(self.e, self.t, extra=extra)
        except (OSError, ValueError, KeyError):
            need = None
        self._disk = (key, now, need)
        return need

    def check(self) -> str:
        """Why Finish cannot go ahead ("" when it can)."""
        f, X = self.f, self.X
        if self.e is None or (self.m is None and self.t is None):
            return "pick a family, a model and a quant first"
        need = self.disk()
        if need is not None and X.disk_error(need):
            return X.disk_error(need)
        if not f["gpus"]:
            return "no card can run this model here"
        if not f["port"].isdigit() or not 1024 <= int(f["port"]) <= 65535:
            return "the port must be a number 1024..65535"
        for a in f["aliases"].split(","):
            a = a.strip()
            if a and (any(c.isspace() for c in a) or "/" in a):
                return f"alias {a!r}: no spaces or slashes"
        if f["save"] and not X.preset_name_ok(f["name"]):
            return "the preset needs a name: letters, digits, . _ - (48 at most)"
        if f["ctx"] > self.e.get("max_ctx", 1 << 30):
            return f"{self.e['title']} holds at most {X.fmt_ctx(self.e['max_ctx'])} of context"
        n = self.layers()
        if f["layout"] == "split" and f["split_at"] and f["gpus"] > 1 and hasattr(X, "split_error"):
            try:
                err = X.split_error(X.split_list(f["split_at"]), n, f["gpus"])
            except ValueError as ex:
                err = str(ex)
            if err:
                return err
        any_style = not hasattr(X, "layout_style") or self.m is None or X.layout_style(self.m["cfg"]) == "any"
        if self.m is not None and f["layout"] == "one" or (self.m is not None and not any_style and
                                                           f["gpus"] != X.gpus_of(self.m["cfg"])):
            err = X.gpus_error(self.m["cfg"], self.need(), self.host, f["gpus"], f["ctx"], f["par"])
            if err:
                return err
        ft = self.fit_now()
        if not self.fit_ok(ft):
            return f"{X.fmt_ctx(f['ctx'])} x {f['par']} does not fit: {ft['words']} (Parameters: lower them)"
        if f["extra"].strip():
            for tok in f["extra"].split():
                if not tok.startswith("--") and tok == f["extra"].split()[0]:
                    return f"custom flags start with --: {tok!r}"
            clash = sorted(set(f["extra"].split()) & (X.option_flags() if hasattr(X, "option_flags") else set()))
            if clash and self.options():
                return f"custom flags {', '.join(clash)}: set them on the Engine options step instead"
        return ""

    def settings(self, for_preset: bool = False) -> dict:
        """The settings to write (apply_settings) or to save as a preset (no secret in it: the key stays in the
        config, a preset only says whether there is one)."""
        f = self.f
        p = {"context": f["ctx"], "concurrency": f["par"], "gpus": f["gpus"],
             **({"card": f["card"]} if f["gpus"] == 1 and f["card"] else {}),
             "port": int(f["port"]) if f["port"].isdigit() else f["port"], "network": f["network"],
             "aliases": [a.strip() for a in f["aliases"].split(",") if a.strip()],
             "api_key": bool(f["api_key"]) if for_preset else (f["key"] if f["api_key"] else False),
             "extra_args": f["extra"].strip()}
        if f["options"] and self.options():
            p["options"] = dict(f["options"])
        if self.layouts() != ["one"] or f["layout"] != "one":
            p["layout"] = f["layout"]
            if f["layout"] == "split" and f["split_at"]:
                p["split_at"] = int(f["split_at"]) if str(f["split_at"]).isdigit() else str(f["split_at"])
            if f["layout"] == "helper":
                p["helper_mib"] = int(f["helper_mib"])
            if f["layout"] == "split" and self.shared_ok():
                p["shared"] = bool(f["shared"])
            if f["layout"] != "one":
                p.pop("card", None)
                if f.get("cards"):
                    p["cards"] = list(f["cards"])
                    p["gpus"] = len(f["cards"])
        if f["kv"]:
            p["kv"] = f["kv"]
        if self.ple_choices():
            p["ple"] = f["ple"] or "disk"
        if self.e and self.e.get("vision"):
            p["vision"] = f["vision"]
            if f["vision"] == "video":
                p["video"] = dict(f["video"])
        if self.m is not None:
            p["model"] = self.m["id"]
        elif self.t is not None:
            p["model"] = self.t["id"]
        return p

    def plan_text(self) -> list[tuple[str, str]]:
        """What Finish will do, step by step: (line, style)."""
        f, out, X = self.f, [], self.X
        if self.m is None and self.t is not None:
            out.append((f"Download {self.t['label']}: {self.t['download'] / 1e9:.1f} GB from {self.e['repo']}, "
                        "check every file, pack it for the engine", "text"))
            need = self.disk()
            if need is not None:
                err = X.disk_error(need)
                out.append((err, "bad") if err else
                           (f"  {need['free'] / 1e9:.0f} GB free on that disk: it fits", "mute"))
        out.append(("Write the settings into " + (f"configs/{self.m['id']}.json" if self.m else
                                                   f"configs/{(self.t or {}).get('id', '?')}.json"), "text"))
        if f["images"] and not self.had_images:
            out.append((f"Add image generation (Qwen-Image-2.1-Turbo {f['images']}, about "
                        f"{IMAGE_GB.get(f['images'], 20)} GB download)", "text"))
        elif not f["images"] and self.had_images:
            out.append(("Take image generation out (its files stay)", "text"))
        if f["save"]:
            out.append((f"Save the preset presets/{f['name'] or '?'}.json", "text"))
        if f["start"]:
            stops = sorted({X.model_label(next((m for m in X.models() if m["id"] == sn["running"]["id"]), None),
                                          sn["running"]["id"])[0] for sn in self.snaps
                            if (self.m and sn["running"]["id"] == self.m["id"]) or
                            (f["gpus"] == 1 and f["card"] in sn["running"]["cards"]) or
                            (f["gpus"] > 1 and (not f.get("cards") or set(f["cards"]) & set(sn["running"]["cards"])))})
            out.append(("Start it" + (f" (this stops {', '.join(stops)} first; you are asked again)" if stops
                                      else ""), "warn" if stops else "text"))
        return out
