"""XeWay's benchmark: how fast a model runs on this machine's cards, and how a setting changes it.

A run takes one installed model, one test and the request counts to try at once (1, 2, 4 ...).  It can compare
settings: the model as it is first, then once more for each change asked for (a layout, the shared pass, the
concurrency, the context, the KV cache, the cards, engine flags).  Every change goes through xeway's own settings
functions (apply_settings, as a preset does); at the end the model's config is put back byte for byte and the servers
that ran before run again.

A run is a process of its own (`xeway bench _run DIR`), so it carries on when the TUI or the web page closes.  It
writes its state to DIR/job.json as it goes (the TUI, the web page and `xeway bench` read that), its requests'
figures to DIR/requests.jsonl, the machine's details to DIR/env.json and its log to DIR/run.log.  DIR is
~/.local/state/xeway/bench/<id>.  One run at a time.

Tests (prompts built in; each request carries the run's own tag, so no cache hands back an earlier answer):
  decode     4 writing prompts, 512 tokens each, thinking off: how fast tokens come out (about a minute a setting)
  prompt     a ~4,000-token document, then a 128-token answer: prompt reading speed and time to first token
  reasoning  5 math questions answered in full, thinking on; answers checked (several minutes a setting)

Figures for each request count: total tokens a second (all answers' tokens / the wall time), each chat's own decode
speed (tokens after the first / the time after the first), time to first token, the engine's decode and prompt
speeds (its timings), MTP draft acceptance, and right answers where a test checks them.

Standard library only: it runs with the system's python3, as xeway does."""
import hashlib
import http.client
import json
import os
import platform
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

DIR = Path.home() / ".local/state/xeway/bench"

TESTS = [
    ("decode", "Decode speed", "4 writing prompts, 512 tokens each, thinking off: how fast answers come out"),
    ("prompt", "Long prompts", "a ~4,000-token document, then a short answer: prompt reading and time to first token"),
    ("reasoning", "Reasoning", "5 math questions answered in full, thinking on, answers checked (takes minutes)"),
]
TEST_KEYS = [k for k, _, _ in TESTS]
AT_ONCE = [[1], [1, 2], [1, 2, 4], [1, 2, 4, 8]]

_WRITE = ["Explain how a B-tree insertion works, step by step, with a short worked example.",
          "Write a Python function that merges overlapping intervals, then explain its complexity.",
          "Describe the water cycle in detail for a high school student.",
          "Write a short essay on the history of the printing press and its effects on Europe."]
_NOTE = "Note {i}: the river town kept records of tides, harvests and travellers in a ledger kept at the harbour office."


def _prime(n: int) -> bool:
    return n > 1 and all(n % d for d in range(2, int(n ** .5) + 1))


_MATH = [("How many positive integers n <= 1000 are divisible by 3 or by 5 but not by 15?",
          sum((n % 3 == 0 or n % 5 == 0) and n % 15 != 0 for n in range(1, 1001))),
         ("What is the remainder when 7^2026 is divided by 1000?", pow(7, 2026, 1000)),
         ("What is the sum of all primes p < 200 with p congruent to 1 modulo 4?",
          sum(p for p in range(200) if _prime(p) and p % 4 == 1)),
         ("In how many permutations of (1,2,3,4,5,6,7) are exactly two elements in their original position?", 924),
         ("How many ordered triples of positive integers (a,b,c) satisfy a < b < c and a + b + c = 40?",
          sum(a < b < 40 - a - b for a in range(1, 40) for b in range(1, 40)))]


def requests_for(test: str, n_at_once: int, tag: str) -> list[dict]:
    """The requests of one round: at least the test's own prompts, and at least one for each request at once."""
    if test == "decode":
        base = [{"text": t, "max_tokens": 512, "think": False, "want": None} for t in _WRITE]
    elif test == "prompt":
        doc = "\n".join(_NOTE.format(i=i) for i in range(190))
        base = [{"text": f"{doc}\n\nIn three sentences, what do the notes say about item {k}?", "max_tokens": 128,
                 "think": False, "want": None} for k in (7, 61, 113, 170)]
    elif test == "reasoning":
        base = [{"text": q + "\nEnd with a line 'ANSWER: <integer>'.", "max_tokens": 16384, "think": True, "want": a}
                for q, a in _MATH]
    else:
        raise ValueError(f"no test {test!r} ({', '.join(TEST_KEYS)})")
    out = []
    for i in range(max(len(base), n_at_once)):
        r = dict(base[i % len(base)])
        r["name"] = f"{test[0].upper()}{i % len(base)}" + (f".{i // len(base)}" if i >= len(base) else "")
        r["text"] = f"[{tag}-{i}] " + r["text"]           # its own first tokens: no cache hands an old answer back
        out.append(r)
    return out


# ------------------------------------------------------------------------------------------------ settings to compare
def value_words(key: str, v, X=None) -> str:
    if key == "shared":
        return "on" if v else "off"
    if key == "context" and X is not None:
        return X.fmt_ctx(int(v))
    if key == "gpus":
        return f"{v} card{'s' if int(v) != 1 else ''}"
    if key == "layout" and X is not None:
        return X.LAYOUT_WORDS.get(v, str(v))
    if key == "extra_args":
        return v or "none"
    if key == "ple" and X is not None:
        return X.PLE_WORDS.get(v, str(v))
    return str(v)


def toggles(X, m: dict) -> list[dict]:
    """The settings a run can compare for model `m`: [{key, title, values, current, note, text}] (text: free input)."""
    cfg = m["cfg"]
    out = []
    lays, why = X.layout_choices(m)
    cur_lay = X.layout_of(cfg)["layout"]
    if len(lays) > 1:
        out.append({"key": "layout", "title": "Layout", "values": lays, "current": cur_lay, "note": why})
    if X.release_has(cfg, "shared-pass"):
        out.append({"key": "shared", "title": "Shared pass", "values": [True, False], "current": X.shared_on(cfg),
                    "note": "a layer split only: chats keep decoding while a prompt is read"})
    try:
        gs, gwhy = X.gpu_choices(cfg, X.model_need(m), X.host_memory())
    except Exception as e:                      # memory figures missing: no card choice
        gs, gwhy = [], str(e)
    if len(gs) > 1 and X.layout_style(cfg) == "split":
        out.append({"key": "gpus", "title": "Cards", "values": gs, "current": X.gpus_of(cfg), "note": gwhy})
    out.append({"key": "concurrency", "title": "Chats at once", "values": list(X.CONCURRENCY),
                "current": X.par_of(cfg), "note": "the server's slots (requests decoded together)"})
    out.append({"key": "context", "title": "Context", "values": list(X.CONTEXTS), "current": X.ctx_of(cfg),
                "note": "each chat's longest conversation (more context: less VRAM for experts)"})
    out.append({"key": "kv", "title": "KV cache", "values": list(X.KV_TYPES), "current": X.arg_of(cfg, "--kv") or "int8",
                "note": "the attention cache's number type"})
    if X.ple_mode(cfg):
        out.append({"key": "ple", "title": "N-gram table", "values": list(X.PLE_MODES), "current": X.ple_mode(cfg),
                    "note": "held in RAM: prompts start a little sooner (~2-9%), decode the same; costs the table's "
                            "size in RAM (locked when the system's locked-memory limit allows)"})
    out.append({"key": "extra_args", "title": "Engine flags", "values": [], "text": True,
                "current": (cfg.get("xeway") or {}).get("extra_args", "") or "",
                "note": "engine flags added for the second run, e.g. --prefill 4096"})
    for t in out:
        t["words"] = {json.dumps(v): value_words(t["key"], v, X) for v in t["values"]}
    return out


def parse_value(key: str, s: str):
    s = s.strip()
    if key == "shared":
        if s.lower() in ("on", "1", "true", "yes"):
            return True
        if s.lower() in ("off", "0", "false", "no"):
            return False
        raise ValueError(f"shared: on or off, not {s!r}")
    if key == "context":
        m = re.fullmatch(r"(\d+)\s*([kKmM]?)", s)
        if not m:
            raise ValueError(f"context: a number of tokens such as 131072 or 128k, not {s!r}")
        return int(m.group(1)) * {"": 1, "k": 1024, "m": 1048576}[m.group(2).lower()]
    if key in ("concurrency", "gpus"):
        if not s.isdigit():
            raise ValueError(f"{key}: a number, not {s!r}")
        return int(s)
    if key == "ple":
        if s.lower() not in ("disk", "ram"):
            raise ValueError(f"ple: disk or ram, not {s!r}")
        return s.lower()
    if key in ("layout", "kv", "extra_args"):
        return s
    raise ValueError(f"no setting {key!r} (layout, shared, gpus, concurrency, context, kv, ple, extra_args)")


def compare_variants(X, m: dict, key: str, values: list) -> list[dict]:
    """The model as it is, then one run for each of `values` of setting `key` that differs from it."""
    tg = next((t for t in toggles(X, m) if t["key"] == key), None)
    if tg is None:
        raise ValueError(f"{key!r} cannot be compared for {m['id']} here")
    out = [{"name": f"as it is ({tg['title']} {value_words(key, tg['current'], X)})", "settings": {}}]
    for v in values:
        if v != tg["current"]:
            out.append({"name": f"{tg['title']} {value_words(key, v, X)}", "settings": {key: v}})
    if len(out) < 2:
        raise ValueError(f"pick a {tg['title'].lower()} other than the current one to compare")
    return out


# ------------------------------------------------------------------------------------------------ runs on disk
def _read(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def _write(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


def _alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def job(jid: str) -> dict | None:
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", jid or ""):
        return None
    j = _read(DIR / jid / "job.json")
    if j and j.get("status") in ("starting", "running", "stopping") and not _alive(j.get("pid")):
        j["status"], j["phase"] = "failed", "the run's process ended without finishing (see run.log)"
    return j


def jobs(limit: int = 100) -> list[dict]:
    """Every run's state, newest first."""
    if not DIR.is_dir():
        return []
    out = []
    for d in sorted((p for p in DIR.iterdir() if p.is_dir()), reverse=True)[:limit]:
        j = job(d.name)
        if j:
            out.append(j)
    return out


def active() -> dict | None:
    for j in jobs(20):
        if j.get("status") in ("starting", "running", "stopping"):
            return j
    return None


def check_spec(X, spec: dict) -> tuple[dict, dict]:
    """The spec made whole and checked, and the model it names; ValueError says what is wrong."""
    m = next((x for x in X.models() if x["id"] == spec.get("model") and not x.get("error")), None)
    if m is None:
        raise ValueError(f"no installed model {spec.get('model')!r}")
    test = spec.get("test") or "decode"
    if test not in TEST_KEYS:
        raise ValueError(f"no test {test!r} ({', '.join(TEST_KEYS)})")
    at = spec.get("at_once") or [1, 2, 4]
    if not isinstance(at, list) or not at or not all(isinstance(n, int) and 1 <= n <= 32 for n in at):
        raise ValueError("at once: request counts from 1 to 32")
    rep = int(spec.get("repeat") or 1)
    if not 1 <= rep <= 5:
        raise ValueError("repeat: 1 to 5")
    variants = spec.get("variants") or [{"name": "as it is", "settings": {}}]
    keys = {"layout", "shared", "gpus", "concurrency", "context", "kv", "ple", "extra_args"}
    for v in variants:
        bad = set(v.get("settings") or {}) - keys
        if bad:
            raise ValueError(f"settings a run can change: {', '.join(sorted(keys))} (not {', '.join(sorted(bad))})")
        v.setdefault("name", ", ".join(f"{k} {value_words(k, x, X)}" for k, x in v["settings"].items()) or "as it is")
    if len(variants) > 8:
        raise ValueError("8 settings at most in one run")
    return {"model": m["id"], "test": test, "at_once": sorted(set(at)), "repeat": rep, "variants": variants}, m


def start(X, spec: dict) -> str:
    """Check `spec` and start its run as a process of its own; its id.  ValueError: refused (says why)."""
    spec, m = check_spec(X, spec)
    a = active()
    if a:
        raise ValueError(f"a benchmark is running already ({a['id']}); stop it first")
    DIR.mkdir(parents=True, exist_ok=True)
    short = re.sub(r"[^A-Za-z0-9]+", "-", m["id"].replace("xeway-", ""))[:40].strip("-")
    jid = time.strftime("%Y%m%d-%H%M%S") + f"-{spec['test']}-{short}"
    d = DIR / jid
    d.mkdir()
    _write(d / "spec.json", spec)
    _write(d / "job.json", {"id": jid, "status": "starting", "phase": "starting", "spec": spec,
                            "model_label": " · ".join(x for x in X.model_label(m, m["id"]) if x),
                            "created": time.strftime("%Y-%m-%d %H:%M:%S"), "results": [], "pid": None})
    log = open(d / "run.log", "ab")
    p = subprocess.Popen([sys.executable, str(X.HERE / "xeway"), "bench", "_run", str(d)], cwd=str(X.HERE),
                         stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    j = _read(d / "job.json")
    if j.get("pid") is None:
        j["pid"] = p.pid
        _write(d / "job.json", j)
    return jid


def stop(jid: str | None = None) -> bool:
    """Ask a run to stop: it ends its requests, puts the config back and restarts what ran before."""
    j = job(jid) if jid else active()
    if not j or j.get("status") not in ("starting", "running") or not _alive(j.get("pid")):
        return False
    try:
        os.kill(int(j["pid"]), signal.SIGTERM)
        return True
    except OSError:
        return False


def remove(jid: str) -> bool:
    j = job(jid)
    if not j or j.get("status") in ("starting", "running", "stopping"):
        return False
    d = DIR / jid
    for f in d.iterdir():
        f.unlink()
    d.rmdir()
    return True


# ------------------------------------------------------------------------------------------------ the run itself
def environment(X) -> dict:
    def sh(cmd):
        try:
            return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception as e:
            return f"error: {e}"
    try:
        source, cards = X.xpus()
        cards = [{k: c.get(k) for k in ("name", "pci", "vram_total", "link", "pcie") if k in c} for c in cards]
    except Exception as e:
        source, cards = f"error: {e}", []
    return {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "host": platform.node(), "kernel": platform.release(),
            "cpu": sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2").strip(),
            "ram_gib": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30, 1),
            "gpu_driver": sh("dpkg-query -W -f='${Package} ${Version}\\n' libze-intel-gpu1 intel-opencl-icd "
                             "intel-igc-core-2 libigc2 2>/dev/null"),
            "cards": cards, "cards_source": source, "xeway": getattr(X, "__version__", "")}


class Runner:
    def __init__(self, X, d: Path):
        self.X, self.d = X, d
        self.spec = _read(d / "spec.json")
        self.state = _read(d / "job.json")
        self.stop_ev = threading.Event()
        self.conns: set = set()
        self.lock = threading.Lock()
        self.tag = hashlib.sha1(d.name.encode()).hexdigest()[:6]

    def log(self, msg: str) -> None:
        print(f"[bench] {time.strftime('%H:%M:%S')} {msg}", flush=True)

    def save(self, **kw) -> None:
        with self.lock:
            self.state.update(kw)
            _write(self.d / "job.json", self.state)

    def phase(self, text: str) -> None:
        self.log(text)
        self.save(phase=text)

    def on_term(self, *_a) -> None:
        if not self.stop_ev.is_set():
            self.stop_ev.set()
            self.save(status="stopping", phase="stopping: ending the requests, then the settings go back")
            with self.lock:
                for c in list(self.conns):
                    try:
                        c.sock and c.sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass

    # one streamed request: its figures
    def ask(self, port: int, key: str | None, model: str, r: dict) -> dict:
        body = {"model": model, "messages": [{"role": "user", "content": r["text"]}], "max_tokens": r["max_tokens"],
                "temperature": 0, "top_p": 1, "seed": 0, "stream": True, "stream_options": {"include_usage": True}}
        if not r["think"]:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        hdr = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
        with self.lock:
            self.conns.add(c)
        t0 = time.time()
        first = None
        usage, timings, text, think, finish = {}, {}, [], [], None
        try:
            c.request("POST", "/v1/chat/completions", json.dumps(body).encode(), hdr)
            resp = c.getresponse()
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status}: {resp.read(300).decode(errors='replace')}")
            while True:
                line = resp.readline()
                if not line:
                    break
                line = line.strip()
                if not line.startswith(b"data:") or line == b"data: [DONE]":
                    continue
                d = json.loads(line[5:])
                for ch in d.get("choices") or []:
                    dl = ch.get("delta") or {}
                    piece, rs = dl.get("content") or "", dl.get("reasoning_content") or ""
                    if (piece or rs) and first is None:
                        first = time.time()
                    text.append(piece)
                    think.append(rs)
                    finish = ch.get("finish_reason") or finish
                usage = d.get("usage") or usage
                timings = d.get("timings") or timings
        finally:
            with self.lock:
                self.conns.discard(c)
            c.close()
        t1 = time.time()
        out = int(usage.get("completion_tokens") or 0)
        body_txt = "".join(text)
        got = re.findall(r"ANSWER:\D{0,6}(-?\d+)", body_txt)
        ttft = (first or t1) - t0
        return {"name": r["name"], "out": out, "prompt": usage.get("prompt_tokens"), "s": round(t1 - t0, 3),
                "ttft": round(ttft, 3), "decode": round((out - 1) / (t1 - first), 1) if first and out > 1 and t1 > first
                else None, "finish": finish,
                "ok": (bool(got) and int(got[-1]) == r["want"]) if r["want"] is not None else None,
                "sha": hashlib.sha256(("".join(think) + "\0" + body_txt).encode()).hexdigest()[:12],
                "timings": {k: timings.get(k) for k in ("prompt_n", "cache_n", "prompt_ms", "predicted_n",
                                                        "predicted_ms", "draft_n", "draft_n_accepted")}}

    def level(self, port, key, model, vi, n, rep) -> dict:
        reqs = requests_for(self.spec["test"], n, f"{self.tag}{vi}{n}{rep}")
        todo = list(reqs)
        done, errs = [], []
        lk = threading.Lock()

        def work():
            while not self.stop_ev.is_set():
                with lk:
                    if not todo:
                        return
                    r = todo.pop(0)
                try:
                    res = self.ask(port, key, model, r)
                except Exception as e:
                    if self.stop_ev.is_set():
                        return
                    with lk:
                        errs.append(f"{r['name']}: {e}")
                    continue
                res.update(variant=vi, at_once=n, rep=rep)
                with lk:
                    done.append(res)
                with open(self.d / "requests.jsonl", "a") as fh:
                    fh.write(json.dumps(res) + "\n")
                self.save(progress={"variant": vi, "at_once": n, "rep": rep, "done": len(done), "total": len(reqs)})

        t0 = time.time()
        ths = [threading.Thread(target=work, daemon=True) for _ in range(n)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        wall = time.time() - t0
        return summarize(done, wall, n, rep, errs)

    def run(self) -> int:
        X = self.X
        if threading.current_thread() is threading.main_thread():     # the run's own process (tests: a thread)
            signal.signal(signal.SIGTERM, self.on_term)
            signal.signal(signal.SIGINT, self.on_term)
        self.save(status="running", pid=os.getpid(), started=time.strftime("%Y-%m-%d %H:%M:%S"))
        env = environment(X)
        _write(self.d / "env.json", env)
        self.save(env={k: env[k] for k in ("kernel", "gpu_driver", "cards", "cpu", "ram_gib", "xeway")})
        m = next(x for x in X.models() if x["id"] == self.spec["model"])
        path = Path(m["path"])
        orig = path.read_bytes()
        before = [sv["id"] for sv in X.servers()]
        touched = False
        results = []
        try:
            for vi, var in enumerate(self.spec["variants"]):
                if self.stop_ev.is_set():
                    break
                res = {"name": var["name"], "settings": var.get("settings") or {}, "levels": [], "error": None}
                results.append(res)
                self.save(results=results)
                path.write_bytes(orig)
                m = next(x for x in X.models() if x["id"] == self.spec["model"])
                try:
                    if res["settings"]:
                        self.phase(f"{var['name']}: writing the settings")
                        X.apply_settings(m, dict(res["settings"]))
                        touched = True
                        m = next(x for x in X.models() if x["id"] == self.spec["model"])
                except (ValueError, OSError) as e:
                    res["error"] = f"the settings were refused: {e}"
                    self.log(res["error"])
                    self.save(results=results)
                    continue
                sv = X.running(m["id"])
                if res["settings"] or sv is None or (vi > 0 and results[vi - 1]["settings"]):
                    self.phase(f"{var['name']}: starting the model")
                    touched = True
                    say_lines: list[str] = []
                    ok = X.start(m, say=lambda s: (say_lines.append(s), self.log(s)))
                    if not ok:
                        res["error"] = "the model did not start: " + (say_lines[-1] if say_lines else "see run.log")
                        self.save(results=results)
                        continue
                if self.stop_ev.is_set():
                    break
                m = next(x for x in X.models() if x["id"] == self.spec["model"])
                res["preset"] = X.preset_of(m)
                res["release"] = X.release_of(m["cfg"]).name
                port, key = X.serve_port(m["cfg"]), X.config_key(m["cfg"])
                self.phase(f"{var['name']}: warming up")
                try:
                    self.ask(port, key, m["id"], {"name": "warm", "text": "Say hello.", "max_tokens": 16,
                                                  "think": False, "want": None})
                except Exception as e:
                    if not self.stop_ev.is_set():
                        res["error"] = f"the model does not answer: {e}"
                        self.save(results=results)
                    continue
                for n in self.spec["at_once"]:
                    for rep in range(self.spec["repeat"]):
                        if self.stop_ev.is_set():
                            break
                        self.phase(f"{var['name']}: {n} at once" + (f", round {rep + 1}" if self.spec["repeat"] > 1
                                                                    else ""))
                        lv = self.level(port, key, m["id"], vi, n, rep)
                        res["levels"].append(lv)
                        self.save(results=results)
                        self.log(f"{var['name']}: {n} at once: {lv['tok_s']} tok/s total, {lv['decode']} a chat, "
                                 f"TTFT {lv['ttft']} s")
        except Exception as e:                       # say it, then still put everything back
            self.log(f"! {type(e).__name__}: {e}")
            self.save(error=f"{type(e).__name__}: {e}")
        finally:
            self.phase("putting the settings back")
            path.write_bytes(orig)
            m = next(x for x in X.models() if x["id"] == self.spec["model"])
            if touched:
                if m["id"] in before:
                    self.phase("restarting the model with its own settings")
                    X.start(m, say=self.log)
                else:
                    sv = X.running(m["id"])
                    if sv:
                        X.stop(only=sv, say=self.log)
            now = {sv["id"] for sv in X.servers()}
            for mid in before:
                if mid not in now:
                    mm = next((x for x in X.models() if x["id"] == mid and not x.get("error")), None)
                    if mm:
                        self.phase(f"restarting {mid}, which ran before the benchmark")
                        X.start(mm, say=self.log)
            failed = all(r.get("error") for r in results) if results else True
            st = "stopped" if self.stop_ev.is_set() else "failed" if failed or self.state.get("error") else "done"
            self.save(status=st, phase={"done": "done", "stopped": "stopped; settings put back",
                                        "failed": "failed; settings put back"}[st],
                      finished=time.strftime("%Y-%m-%d %H:%M:%S"), progress=None)
            self.log(f"finished: {st}")
        return 0


def summarize(done: list[dict], wall: float, n: int, rep: int, errs: list[str]) -> dict:
    def mean(xs):
        xs = [x for x in xs if isinstance(x, (int, float))]
        return round(sum(xs) / len(xs), 2) if xs else None
    tok = sum(r["out"] for r in done)
    pn = sum(r["timings"].get("prompt_n") or 0 for r in done)
    pms = sum(r["timings"].get("prompt_ms") or 0 for r in done)
    gn = sum(r["timings"].get("predicted_n") or 0 for r in done)
    gms = sum(r["timings"].get("predicted_ms") or 0 for r in done)
    dn = sum(r["timings"].get("draft_n") or 0 for r in done)
    da = sum(r["timings"].get("draft_n_accepted") or 0 for r in done)
    checked = [r for r in done if r["ok"] is not None]
    return {"at_once": n, "rep": rep, "requests": len(done), "tokens": tok, "wall": round(wall, 2),
            "tok_s": round(tok / wall, 1) if wall > 0 and tok else None, "decode": mean([r["decode"] for r in done]),
            "ttft": mean([r["ttft"] for r in done]),
            "engine_decode": round(gn / gms * 1000, 1) if gms else None,
            "prompt_tok_s": round(pn / pms * 1000) if pms else None,
            "drafts": round(100 * da / dn) if dn else None,
            "right": f"{sum(1 for r in checked if r['ok'])}/{len(checked)}" if checked else None,
            "errors": errs}


# ------------------------------------------------------------------------------------------------ reading results
COLUMNS = [("at_once", "at once", "{}"), ("tok_s", "tok/s", "{:.1f}"), ("decode", "a chat", "{:.1f}"),
           ("ttft", "TTFT s", "{:.2f}"), ("prompt_tok_s", "prompt tok/s", "{}"), ("drafts", "drafts %", "{}"),
           ("right", "right", "{}")]


def table_rows(j: dict) -> list[dict]:
    """One row per setting and request count (repeats averaged), with the change in tok/s against the first setting."""
    rows, base = [], {}
    for vi, res in enumerate(j.get("results") or []):
        if res.get("error") and not res.get("levels"):
            rows.append({"variant": res["name"], "error": res["error"]})
            continue
        by: dict = {}
        for lv in res.get("levels") or []:
            by.setdefault(lv["at_once"], []).append(lv)
        for n, lvs in sorted(by.items()):
            row = {"variant": res["name"], "at_once": n}
            for k in ("tok_s", "decode", "ttft", "engine_decode", "prompt_tok_s", "drafts"):
                xs = [lv[k] for lv in lvs if lv.get(k) is not None]
                row[k] = round(sum(xs) / len(xs), 2) if xs else None
            rights = [lv["right"] for lv in lvs if lv.get("right")]
            if rights:
                a = sum(int(r.split("/")[0]) for r in rights)
                b = sum(int(r.split("/")[1]) for r in rights)
                row["right"] = f"{a}/{b}"
            if vi == 0:
                base[n] = row.get("tok_s")
            elif base.get(n) and row.get("tok_s"):
                row["delta"] = round(100 * (row["tok_s"] / base[n] - 1), 1)
            rows.append(row)
    return rows


def report(j: dict) -> list[str]:
    """A run as text: what ran, then its table."""
    sp = j.get("spec") or {}
    env = j.get("env") or {}
    test = dict((k, t) for k, t, _ in TESTS).get(sp.get("test"), sp.get("test"))
    out = [f"{j['id']}: {j.get('status')} - {j.get('phase', '')}",
           f"  {j.get('model_label') or sp.get('model')}: {test}, {', '.join(map(str, sp.get('at_once') or []))} at once"
           + (f", {sp['repeat']} rounds" if (sp.get("repeat") or 1) > 1 else ""),
           f"  kernel {env.get('kernel', '?')}, {len(env.get('cards') or [])} card(s)"
           + (f": {', '.join(sorted({c.get('name') or '?' for c in env.get('cards') or []}))}" if env.get("cards") else "")]
    rows = table_rows(j)
    if not rows:
        return out + ["  (no figures yet)"]
    vw = max(8, min(36, max(len(r["variant"]) for r in rows)))
    out.append("  " + f"{'setting':<{vw}}  " + "  ".join(f"{h:>{max(7, len(h))}}" for _, h, _ in COLUMNS) + "   change")
    for r in rows:
        if r.get("error"):
            out.append(f"  {r['variant'][:vw]:<{vw}}  {r['error']}")
            continue
        cells = []
        for k, h, f in COLUMNS:
            v = r.get(k)
            cells.append(f"{(f.format(v) if v is not None else '-'):>{max(7, len(h))}}")
        d = r.get("delta")
        out.append(f"  {r['variant'][:vw]:<{vw}}  " + "  ".join(cells) + (f"   {d:+.1f}%" if d is not None else ""))
    return out


# ------------------------------------------------------------------------------------------------ the web API (router)
class Api:
    """What the router's /api/bench answers: options, runs, start and stop.  `X` is the xeway module."""

    def __init__(self, X):
        self.X = X
        self._opts = (0.0, None)

    def options(self) -> dict:
        t, v = self._opts
        if v is not None and time.monotonic() - t < 10:
            return v
        X = self.X
        on = {sv["id"] for sv in X.servers()}
        ms = []
        for m in X.models():
            if m.get("error"):
                continue
            try:
                tg = toggles(X, m)
            except Exception as e:
                tg, err = [], str(e)
            else:
                err = None
            ms.append({"id": m["id"], "label": " · ".join(x for x in X.model_label(m, m["id"]) if x),
                       "running": m["id"] in on, "toggles": tg, "error": err})
        ms.sort(key=lambda x: (not x["running"], x["label"]))
        v = {"tests": [{"key": k, "title": t, "about": a} for k, t, a in TESTS], "at_once": AT_ONCE, "models": ms}
        self._opts = (time.monotonic(), v)
        return v

    def state(self) -> dict:
        js = jobs(50)
        for j in js:
            j["rows"] = table_rows(j)
        return {"active": next((j for j in js if j.get("status") in ("starting", "running", "stopping")), None),
                "jobs": js}

    def start(self, spec: dict) -> str:
        if spec.get("compare"):
            m = next((x for x in self.X.models() if x["id"] == spec.get("model")), None)
            if m is None:
                raise ValueError(f"no installed model {spec.get('model')!r}")
            c = spec.pop("compare")
            spec["variants"] = compare_variants(self.X, m, c.get("key"), list(c.get("values") or []))
        self._opts = (0.0, None)
        return start(self.X, spec)

    def stop(self, jid: str | None) -> bool:
        return stop(jid)

    # ---- the web page /settings: each model's settings as the TUI shows them, written through xeway's own functions
    def settings(self) -> dict:
        X = self.X
        on = {sv["id"] for sv in X.servers()}
        busy = (active() or {}).get("model")
        ms = []
        for m in X.models():
            if m.get("error"):
                continue
            try:
                tg = [t for t in toggles(X, m) if t["key"] != "extra_args"]
                err = None
            except Exception as e:
                tg, err = [], str(e)
            u = X.update_of(m["id"]) if hasattr(X, "update_of") else None
            ms.append({"id": m["id"], "label": " · ".join(x for x in X.model_label(m, m["id"]) if x),
                       "running": m["id"] in on, "toggles": tg, "error": err,
                       "note": "a benchmark is running on it" if busy == m["id"] else "",
                       "update": X.update_words(u) if u else "",
                       "update_gb": round(sum(c.get("size") or 0 for c in u["changed"]) / 1e9, 1) if u else 0})
        ms.sort(key=lambda x: (not x["running"], x["label"]))
        ku = X.known_updates() if hasattr(X, "known_updates") else {}
        with self._upd_lock:
            job = dict(self._upd) if self._upd else None
        return {"models": ms, "updates_checked": ku.get("checked"), "update_job": job}

    # ---- the Hub's newer model files (xeway's check_updates / update_size), one job at a time
    _upd: dict = {}
    _upd_lock = threading.Lock()

    def _upd_run(self, what: str, model: str | None, fn) -> None:
        with self._upd_lock:
            if self._upd.get("status") == "running":
                raise ValueError(f"busy: {self._upd['what']}")
            self._upd = {"what": what, "model": model, "status": "running", "progress": "", "started": time.time()}

        def progress(msg):
            with self._upd_lock:
                self._upd["progress"] = str(msg).strip()[-160:]

        def go():
            try:
                note = fn(progress)
                status = "done"
            except Exception as e:      # noqa: BLE001 - the page shows it
                note, status = str(e), "failed"
            with self._upd_lock:
                self._upd.update(status=status, note=note, progress="", ended=time.time())
            self._opts = (0.0, None)
        threading.Thread(target=go, daemon=True).start()

    def check_updates(self, say=print) -> dict:
        """Asks the Hub whether the installed models' files have changed (in the background: a few seconds)."""
        X = self.X

        def fn(progress):
            progress("asking the Hub")
            rows = X.check_updates(say=say)
            n = sum(1 for u in rows if u["state"] == "update")
            return f"{n} model(s) have newer files on the Hub" if n else "every installed model is current"
        self._upd_run("checking the Hub", None, fn)
        return {"note": "checking the Hub for newer model files"}

    def update(self, req: dict, say=print) -> dict:
        """Brings model `req["model"]` up to the Hub's files (update_size) in the background; it must be stopped."""
        X = self.X
        m = next((x for x in X.models() if x["id"] == req.get("model") and not x.get("error")), None)
        if m is None:
            raise ValueError(f"no installed model {req.get('model')!r}")
        if m["id"] in {sv["id"] for sv in X.servers()}:
            raise ValueError(f"{m['id']} is running: stop it first (its update replaces the files it reads)")
        if active():
            raise ValueError("a benchmark is running: update after it")

        def fn(progress):
            et = X.size_of_config(m)
            if et is None:
                raise ValueError("the Hub did not answer")
            ok = X.update_size(*et, say=say, progress=progress)
            if not ok:
                raise ValueError("the update did not finish (the router's log says why)")
            return f"{m['id']} updated: start it to use the new files"
        self._upd_run(f"updating {m['id']}", m["id"], fn)
        return {"note": f"updating {m['id']}: downloading what changed, then making its packs again (minutes)"}

    def apply(self, req: dict, say=print) -> dict:
        """Write `req["settings"]` ({key: value} from settings()) into model `req["model"]`'s config; with
        req["restart"] and the model running, start it again in the background (it takes them then)."""
        X = self.X
        m = next((x for x in X.models() if x["id"] == req.get("model")), None)
        if m is None:
            raise ValueError(f"no installed model {req.get('model')!r}")
        if active():
            raise ValueError("a benchmark is running: its end puts the settings back, so change them after it")
        p = dict(req.get("settings") or {})
        allowed = {t["key"] for t in toggles(X, m)} - {"extra_args"}
        bad = set(p) - allowed
        if bad:
            raise ValueError(f"settings this page writes for {m['id']}: {', '.join(sorted(allowed))}")
        if not p:
            raise ValueError("nothing changed")
        if p.get("layout") == "tensor" and X.tp_missing(m["cfg"]):
            # the halves take minutes: made, written and started in the background
            def later():
                try:
                    X.apply_settings(m, p, say=say)
                    self._opts = (0.0, None)
                    if req.get("restart") and m["id"] in {sv["id"] for sv in X.servers()}:
                        X.start(next(x for x in X.models() if x["id"] == m["id"]), say=say)
                except Exception as e:      # noqa: BLE001 - the router's log tells
                    say(f"! {m['id']}: tensor parallel: {e}")
            threading.Thread(target=later, daemon=True).start()
            return {"note": "making the model's halves for tensor parallel (a few minutes, about as much disk again as "
                            "the model); the setting is written then" + (" and it restarts" if req.get("restart") else "")}
        X.apply_settings(m, p)
        self._opts = (0.0, None)
        running = m["id"] in {sv["id"] for sv in X.servers()}
        if req.get("restart") and running:
            m2 = next(x for x in X.models() if x["id"] == m["id"])
            threading.Thread(target=X.start, args=(m2,), kwargs={"say": say}, daemon=True).start()
            return {"note": "saved; restarting it now (the Monitor shows when it is ready)"}
        return {"note": "saved; it takes them at its next start" if running else "saved"}
