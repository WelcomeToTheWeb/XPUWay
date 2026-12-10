# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Wide-window A/B: concurrency 4/6/8 x XESTRATA_WIDE_WINDOW off/on, one engine restart per arm, same prompts.

    python tools/wide_window_ab.py [--yes]            # the production config by default
    python tools/wide_window_ab.py CONFIG --conc 4,6,8 --wide off,on --rounds 1

Item 5 of .out/investigate-2026-12-09.md: the batch window's row count is chosen from the slot count
(generate.cpp sizes it with `window_rows_for(o.batch > kVerifyNarrowT)`), while batch MTP gives every slot
two rows (its token and its MTP proposal, in generate.cpp's batch_step), so an 8-row window holds 4 slots
and c5-c8 rotate through it instead of widening.  This tool measures what `--wide-window on` (a 16-row
window, so all of c4-c8 fit in one) does to decode at each concurrency, against the narrow window the run
uses today.

Conventions of ab_engine.py: the server is started per arm from a copy of the config (the release the
config's engine came from, as the xeway launcher starts it), a warm-up request first, greedy fixed prompts,
the server's own `timings` recorded per request, figures compared over rounds.  Conventions of
xeway_bench.py: streamed requests (time to first token measured client-side, the engine's figures on the
finishing chunk), and every prompt tagged with the arm and round so no cache hands an old answer back.

Guardrails - the tool refuses to start an arm while anything else may own the GPUs:
  * /health is probed on the run's --port, every --refuse-port and the config's "xeway"."port": an answer
    means a server is there, and the run refuses;
  * /proc is scanned for a running engine (`<the config's exe> --serve`) or another serve/server.py: found
    means the run refuses (production still up, a bench running);
  * a lock file in the temp dir refuses a second wide_window_ab at the same time.
It never stops or restarts a server it did not start, and it writes only to its temp dir and --log: the
config's --expert-profile-save and --conversation-save are repointed into the temp dir, so production's
~/.local/state/xeway state is only read.

--dry-run prints the whole plan (the commands, the config overrides, the request matrix), checks the files
and reports what a real run would refuse on, without starting anything.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import random
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ENGINE_ROOT = Path(__file__).resolve().parents[1]          # the engine checkout (serve/, tools/)
sys.path.insert(0, str(ENGINE_ROOT))
from serve import envvars  # noqa: E402  (the one reader of XESTRATA_* / STRATA_* env, AGENTS.md)

DEFAULT_CONFIG_NAME = "xeway-qwen4-35b-a3b-q8-0.json"      # the production config this tool was written for

# ---- the fixed prompt set: two few-thousand-token prompts (a seeded word list, as ab_engine.py's) and four
# short writing prompts.  Every arm cycles the same set, tagged per arm and round (xeway_bench.py's rule: no
# cache hands an old answer back).
VOCAB = ("river stone market lantern copper winter garden signal harbor needle orbit velvet canyon ember "
         "ledger quartz meadow anchor violet thunder").split()


def long_prompt(seed: int, words: int) -> str:
    rng = random.Random(seed)
    body = " ".join(rng.choice(VOCAB) for _ in range(words))
    return (f"Here is a list of words:\n{body}\n\nSummarize what kinds of words appear in the list, "
            "in five sentences.")


SHORT_PROMPTS = (
    "Write a Python function that merges two sorted lists into one sorted list, with a docstring and two tests.",
    "Explain in two paragraphs how a refrigerator moves heat from inside to outside.",
    "List ten practical tips for learning a new language as an adult, one sentence each.",
    "Describe the water cycle in detail for a high school student.",
)


def prompt_set(long_words: int) -> list[tuple[str, str]]:
    """(kind, text) of the fixed set: the long prompts first, then the shorts."""
    return ([("long", long_prompt(7 + i, long_words)) for i in (0, 1)]
            + [("short", p) for p in SHORT_PROMPTS])


# ---- the engine's own lines in its log: generate.cpp's batch loop, printed when the batch goes idle (the
# serial-group path and the pipelined one); the start's INFO line and the --batch warnings (a window's rows,
# slots dropped for VRAM).
RE_BATCH = re.compile(r"xestrata batch: (\d+) windows, avg ([\d.]+) rows, ([\d.]+) ms/window")
RE_MTP = re.compile(r"xestrata batch: MTP proposals accepted (\d+) of (\d+) \(([\d.]+)%\)")
RE_PIPE = re.compile(r"xestrata batch \(pipelined, \d+ groups of \d+\): (\d+) group-steps, (\d+) rows in (\d+) ms "
                     r"= ([\d.]+) rows/s")
RE_PIPE_MTP = re.compile(r"(\d+) of (\d+) MTP proposals kept")
RE_INFO_SLOTS = re.compile(r"batch_slots=(\d+)")
RE_INFO_SPEC = re.compile(r"spec=(\d+)")
RE_DROP = re.compile(r"--batch (\d+): (\d+) slots run")
RE_WINDOW = re.compile(r"a window holds (\d+) rows, so (\d+) slots")


def read_from(path: Path, off: int) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(off)
            return f.read().decode(errors="replace")
    except OSError:
        return ""


def wait_batch_stats(path: Path, off: int, settle_s: float, timeout_s: float) -> str:
    """The engine prints its batch-window figures when the batch goes idle; wait for them (and for the file to
    stop growing), then return everything written since `off`."""
    t0 = time.time()
    last_len, last_change = -1, time.time()
    while time.time() - t0 < timeout_s:
        text = read_from(path, off)
        seen = bool(RE_BATCH.search(text) or RE_PIPE.search(text))
        if seen and len(text) == last_len and time.time() - last_change >= settle_s:
            return text
        if len(text) != last_len:
            last_len, last_change = len(text), time.time()
        time.sleep(1.0)
    return read_from(path, off)


def parse_batch_log(text: str) -> dict:
    """The arm's batch figures: windows, rows (tokens) per window, ms/window, MTP acceptance, the slots the
    engine actually runs, and any --batch warning it said."""
    out: dict = {"batch_windows": 0, "rows_per_window": None, "ms_per_window": None, "rows_per_s": None,
                 "mtp_accepted": 0, "mtp_proposed": 0, "mtp_pct": None, "batch_slots": None, "spec": None,
                 "warnings": []}
    m = RE_BATCH.search(text)
    if m:                                   # the serial group's line (generate.cpp's "xestrata batch: ...")
        out["batch_windows"] = int(m.group(1))
        out["rows_per_window"] = float(m.group(2))
        out["ms_per_window"] = float(m.group(3))
    m = RE_PIPE.search(text)
    if m:                                   # the pipelined groups' line (batch-groups above 1)
        out["batch_windows"] = int(m.group(1))
        out["rows_per_window"] = round(int(m.group(2)) / max(1, int(m.group(1))), 2)
        out["ms_per_window"] = round(int(m.group(3)) / max(1, int(m.group(1))), 2)
        out["rows_per_s"] = float(m.group(4))
    m = RE_MTP.search(text) or RE_PIPE_MTP.search(text)
    if m:
        out["mtp_accepted"], out["mtp_proposed"], out["mtp_pct"] = int(m.group(1)), int(m.group(2)), float(m.group(3))
    m = RE_INFO_SLOTS.search(text)
    if m:
        out["batch_slots"] = int(m.group(1))
    m = RE_INFO_SPEC.search(text)
    if m:
        out["spec"] = int(m.group(1))
    for rx in (RE_DROP, RE_WINDOW):
        for m in rx.finditer(text):
            out["warnings"].append(m.group(0))
    return out


# ---- talking to a server
def health(port: int, timeout: float = 3.0):
    """None when nothing answers /health; otherwise a short text proving a server is there (its body, or the
    HTTP status)."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout) as r:
            return r.read(160).decode(errors="replace")
    except urllib.error.HTTPError as e:
        return f"HTTP {e.code}"
    except Exception:
        return None


def ask(port: int, req: dict, timeout: float = 1800.0) -> dict:
    """One streamed request's figures (xeway_bench.py's ask): TTFT client-side, the engine's `timings` on the
    finishing chunk."""
    body = {"messages": [{"role": "user", "content": req["text"]}], "max_tokens": req["max_tokens"],
            "temperature": 0, "top_p": 1, "seed": 0, "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
            "script_guard": "off"}                     # never the script guard in a measurement (ab_engine.py)
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    t0 = time.perf_counter()
    first = None
    usage: dict = {}
    timings: dict = {}
    finish = None
    try:
        c.request("POST", "/v1/chat/completions", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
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
                if (dl.get("content") or dl.get("reasoning_content")) and first is None:
                    first = time.perf_counter()
                finish = ch.get("finish_reason") or finish
            usage = d.get("usage") or usage
            timings = d.get("timings") or timings
    finally:
        c.close()
    t1 = time.perf_counter()
    out = int(usage.get("completion_tokens") or 0)
    return {"name": req["name"], "kind": req["kind"], "out": out, "finish": finish,
            "prompt_tokens": usage.get("prompt_tokens"),
            "ttft_s": round((first or t1) - t0, 3), "wall_s": round(t1 - t0, 3),
            "decode_client": round((out - 1) / (t1 - first), 1) if first and out > 1 and t1 > first else None,
            "engine_decode": timings.get("predicted_per_second"),
            "engine_decode_ms": timings.get("predicted_ms"),
            "prompt_ms": timings.get("prompt_ms"), "prompt_n": timings.get("prompt_n"),
            "cache_n": timings.get("cache_n"),
            "draft_n": timings.get("draft_n"), "draft_n_accepted": timings.get("draft_n_accepted")}


def run_wave(port: int, reqs: list[dict]) -> tuple[list[dict], float]:
    """All of the arm's requests at once (a barrier: they reach the server together), one thread each."""
    results: list = [None] * len(reqs)
    barrier = threading.Barrier(len(reqs))

    def work(i: int) -> None:
        try:
            barrier.wait(600)
            results[i] = ask(port, reqs[i])
        except Exception as e:                      # noqa: BLE001 - one request's failure is the arm's figure
            results[i] = {"name": reqs[i]["name"], "kind": reqs[i]["kind"], "error": str(e)}

    threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(len(reqs))]
    t0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return [r for r in results if r is not None], time.time() - t0


# ---- the servers it starts
CUR: dict = {"proc": None}                          # the server of the arm in flight, for the signal handlers


def server_env(base: dict, rel: Path) -> dict:
    """The server process's environment, as the xeway launcher gives it (its launch()): the release's libraries
    first, the config's "xeway"."server_env" knobs, and no ONEAPI_DEVICE_SELECTOR of the shell's (the config's
    own "env" carries this model's choice, and serve/server.py's child_env applies it)."""
    env = dict(os.environ)
    libs = [str(rel / "engine/lib")]
    if (rel / ".venv/lib/libsycl.so.9").exists():
        libs.append(str(rel / ".venv/lib"))
    if env.get("LD_LIBRARY_PATH"):
        libs.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(libs)
    env["ZES_ENABLE_SYSMAN"] = "1"
    env.setdefault("SYCL_CACHE_PERSISTENT", "1")
    env.setdefault("XESTRATA_UPDATE_CHECK", "0")
    env.update({k: str(v) for k, v in ((base.get("xeway") or {}).get("server_env") or {}).items()})
    env.pop("ONEAPI_DEVICE_SELECTOR", None)
    return env


def start_server(py: Path, server: Path, config_path: Path, port: int, env: dict, log) -> subprocess.Popen:
    """As the xeway launcher starts it (`--engine xestrata`, the release tree's serve/server.py, its own session so
    the whole tree can be signalled), with the output in `log`."""
    return subprocess.Popen([str(py), str(server), "--engine", "xestrata", "--config", str(config_path),
                             "--host", "127.0.0.1", "--port", str(port)],
                            cwd=str(server.parents[1]), env=env, stdout=log, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, start_new_session=True)


def stop_server(proc: subprocess.Popen | None) -> None:
    """The server this tool started (and its engine with it): the session's SIGTERM, then SIGKILL."""
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        proc.terminate()
    try:
        proc.wait(90)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            pass
    CUR["proc"] = None


def wait_ready(port: int, proc: subprocess.Popen, engine_log: Path, timeout: float) -> None:
    """ab_engine.py's wait_ready, with the engine log's tail on a start failure (a VRAM refusal says so there)."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}; engine log tail:\n" + tail(engine_log, 30))
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(3)
    raise TimeoutError(f"server not ready in {timeout:.0f} s; engine log tail:\n" + tail(engine_log, 30))


def tail(path: Path, lines: int) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return "(no log)"


# ---- guardrails
def foreign_servers(exe_names: set[str]) -> list[str]:
    """The /proc scan: pids whose command looks like a XeWay engine (`<exe> --serve`) or another serve/server.py.
    The tool's own process never matches (its command line is this script's)."""
    found = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            cmd = [c for c in (p / "cmdline").read_bytes().decode(errors="replace").split("\0") if c]
        except OSError:
            continue
        if not cmd:
            continue
        base = Path(cmd[0]).name
        is_engine = base in exe_names and "--serve" in cmd
        is_server = len(cmd) > 1 and Path(cmd[1]).name == "server.py" and "serve" in str(Path(cmd[1]).parent)
        if is_engine or is_server:
            port = ""
            if "--port" in cmd and cmd.index("--port") + 1 < len(cmd):
                port = " (port " + cmd[cmd.index("--port") + 1] + ")"
            found.append(f"pid {p.name}{port}: {' '.join(cmd[:8])}")
    return found


def guardrail_problems(args, cfg: dict, exe_names: set[str]) -> list[str]:
    """What refuses a real run: a live /health on any port to check, or a server process already running."""
    problems = []
    ports = {args.port, *args.refuse_port}
    xport = (cfg.get("xeway") or {}).get("port")
    if isinstance(xport, int):
        ports.add(xport)
    for port in sorted(ports):
        body = health(port)
        if body is not None:
            problems.append(f"port {port} answers /health ({body[:80]!r}): a server is already there")
    problems += foreign_servers(exe_names)
    return problems


def take_lock() -> Path:
    """One wide_window_ab at a time: a lock file in the temp dir with the pid in it."""
    lock = Path(tempfile.gettempdir()) / "wide_window_ab.lock"
    try:
        pid = int(lock.read_text().strip())
        os.kill(pid, 0)
        sys.exit(f"REFUSED: another wide_window_ab is running (pid {pid}, {lock}); wait for it or remove {lock}")
    except (OSError, ValueError):
        pass
    lock.write_text(str(os.getpid()))
    return lock


# ---- the plan
def resolve_paths(config_arg: str | None) -> tuple[Path, dict, Path, Path, Path]:
    """(config, its JSON, release root, python, server.py): the release the config's engine came from (as the
    xeway launcher finds it), else this checkout's own serve/."""
    path = None
    if config_arg:
        path = Path(config_arg).expanduser()
    elif ab_config := envvars.get("AB_CONFIG"):
        path = Path(ab_config).expanduser()
    else:
        cand = ENGINE_ROOT.parent / "configs" / DEFAULT_CONFIG_NAME
        if cand.exists():
            path = cand
    if path is None or not path.exists():
        sys.exit(f"no config: give one, or set XESTRATA_AB_CONFIG (looked for {config_arg or DEFAULT_CONFIG_NAME})")
    base = json.loads(path.read_text())
    exe = Path(str(base.get("exe") or ""))
    rel = exe.resolve().parents[1] if str(exe) else ENGINE_ROOT
    server = rel / "serve" / "server.py"
    if not server.exists():
        rel, server = ENGINE_ROOT, ENGINE_ROOT / "serve" / "server.py"
    py = rel / ".venv/bin/python"
    if not py.exists():
        py = Path(sys.executable)
    return path, base, rel, py, server


def exe_names_of(base: dict) -> set[str]:
    """The engine binary names the guardrail scan looks for: the config's own, and the two this engine ships."""
    return {Path(str(base.get("exe") or "")).name, "strata", "xestrata"} - {""}   # strata: upstream's program name


def arm_config(base: dict, n: int, wide: str, port: int, tmp: Path) -> dict:
    """The config of one arm: its own port, `parallel` = the concurrency, `wide_window`, its own engine log,
    and every path the engine may WRITE repointed into the arm's temp dir (production's state is only read)."""
    cfg = json.loads(json.dumps(base))
    cfg["port"] = port
    cfg["parallel"] = n
    cfg["wide_window"] = wide
    cfg["log"] = str(tmp / "engine.log")
    args = list(cfg.get("args") or [])
    for flag, name in (("--expert-profile-save", "expert-profile-save.bin"),
                       ("--conversation-save", "conv-save")):
        if flag in args:
            i = args.index(flag)
            if i + 1 < len(args):
                args[i + 1] = str(tmp / name)
    cfg["args"] = args
    return cfg


def wave_requests(tag: str, n: int, pset: list[tuple[str, str]], max_new: int) -> list[dict]:
    """The arm's requests: n of them at once, the fixed set cycled, each tagged so no cache answers it."""
    return [{"name": f"{tag}#{i}", "kind": kind,
             "text": f"[{tag}#{i}] {text}", "max_tokens": max_new}
            for i, (kind, text) in enumerate((pset[i % len(pset)] for i in range(n)))]


def arm_order(concs: list[int], wides: list[str]) -> list[tuple[str, int, str]]:
    """The arms in run order: each concurrency's wide values beside each other (the pair sees the same thermal
    state, so the comparison inside a pair is the fair one)."""
    return [(f"c{n}-{w}", n, w) for n in concs for w in wides]


def print_plan(args, base: dict, config: Path, rel: Path, py: Path, server: Path,
               arms: list[tuple[str, int, str]], pset: list[tuple[str, str]]) -> None:
    print(f"config      {config}")
    print(f"engine      {base.get('exe')}")
    print(f"server      {server}  ({py})")
    xport = (base.get("xeway") or {}).get("port")
    ports = sorted({args.port, *args.refuse_port} | ({xport} if isinstance(xport, int) else set()))
    print(f"port        {args.port}   health-checked before the run: {ports}")
    print(f"arms        {', '.join(name for name, _, _ in arms)}   rounds {args.rounds}")
    print(f"requests    {args.max_new} tokens each, greedy (temperature 0, seed 0), thinking off; per arm one")
    print("            wave of `concurrency` requests started together, the fixed set cycled:")
    for kind, text in pset:
        shown = text if len(text) <= 72 else text[:69] + "..."
        print(f"              {kind:5s} {len(text.split()):5d} words  {shown!r}")
    print("per-arm config overrides: parallel=<concurrency>, wide_window=<off|on>, port, log=<temp>,")
    print("            --expert-profile-save and --conversation-save repointed into the temp dir")
    print("command per arm (the xeway launcher's own form):")
    for name, n, wide in arms:
        print(f"  {name:8s} {py} {server} --engine xestrata --config <temp {name}.json> "
              f"--host 127.0.0.1 --port {args.port}   # parallel={n}, wide_window={wide}")
    print("engine log figures per arm: windows, avg rows (tokens per check), ms/window, rows/s, MTP proposals")
    print("accepted of proposed; per request: TTFT, decode tok/s (client-side and the engine's), prompt tokens.")
    print(f"records     {args.log} (jsonl: one row per request, one per arm) + this run's temp dir")


def validate(base: dict, config: Path, py: Path, server: Path) -> list[str]:
    """What must exist for a real run (checked in --dry-run too)."""
    bad = []
    if not config.exists():
        bad.append(f"config not found: {config}")
    if not server.exists():
        bad.append(f"server.py not found: {server}")
    if not py.exists():
        bad.append(f"python not found: {py}")
    exe = Path(str(base.get("exe") or ""))
    if not str(exe):
        bad.append("the config has no \"exe\"")
    elif not exe.exists():
        bad.append(f"engine not found: {exe}")
    elif not os.access(exe, os.X_OK):
        bad.append(f"engine not executable: {exe}")
    tok = base.get("tokenizer")
    if tok and not Path(tok).exists():
        bad.append(f"tokenizer not found: {tok}")
    cwd = base.get("cwd")
    if cwd and not Path(cwd).exists():
        bad.append(f"config cwd not found: {cwd}")
    return bad


# ---- one arm
def run_arm(args, base: dict, rel: Path, py: Path, server: Path,
            name: str, n: int, wide: str, rnd: int, pset: list[tuple[str, str]], out) -> dict:
    """One arm: start the server, warm it, run the wave, collect the engine's batch figures, stop it."""
    tmp = Path(tempfile.mkdtemp(prefix=f"wide_window_ab_{name}_r{rnd}_"))
    cfg = arm_config(base, n, wide, args.port, tmp)
    cpath = tmp / f"{name}.json"
    cpath.write_text(json.dumps(cfg, indent=1))
    env = server_env(base, rel)
    # The switch twice over, so the two readers agree: the config's "wide_window" becomes the engine's
    # --wide-window (serve/server.py), and the environment carries the same choice (the engine reads
    # XESTRATA_WIDE_WINDOW at start).  The environment takes 0/1/auto, NOT on/off: include/strata/platform/
    # env.hpp's env_auto reads any other word as 0, i.e. off (XESTRATA_WIDE_WINDOW=on would mean off).
    env["XESTRATA_WIDE_WINDOW"] = {"off": "0", "on": "1", "auto": "auto"}[wide]
    slog = open(tmp / "server.log", "w")
    engine_log = tmp / "engine.log"
    print(f"[{name} round {rnd}] starting (parallel={n}, wide_window={wide}); engine log {engine_log}", flush=True)
    proc = start_server(py, server, cpath, args.port, env, slog)
    CUR["proc"] = proc
    row: dict = {"kind": "arm", "arm": name, "round": rnd, "concurrency": n, "wide_window": wide,
                 "tmp": str(tmp)}
    try:
        wait_ready(args.port, proc, engine_log, args.ready_timeout)
        # the warm-up (ab_engine.py's): one short answer, out of the measurement
        try:
            ask(args.port, {"name": f"{name}-warmup", "kind": "warmup", "text": "Say hi.", "max_tokens": 8})
        except Exception as e:                    # noqa: BLE001 - a warm-up that fails is said, not fatal
            print(f"[{name}] warm-up failed: {e}", flush=True)
        off = engine_log.stat().st_size if engine_log.exists() else 0
        reqs = wave_requests(f"{name}r{rnd}", n, pset, args.max_new)
        results, wall = run_wave(args.port, reqs)
        text = wait_batch_stats(engine_log, off, args.settle, max(30.0, args.settle * 4))
        row.update(parse_batch_log(text))
        ok = [r for r in results if not r.get("error")]
        errs = [r for r in results if r.get("error")]
        total = sum(r.get("out") or 0 for r in ok)
        row.update({"wall_s": round(wall, 2), "requests": len(ok), "errors": len(errs),
                    "total_tok_s": round(total / wall, 1) if wall > 0 and total else None,
                    "total_tokens": total})
        for key in ("ttft_s", "decode_client", "engine_decode", "prompt_n"):
            vals = [r[key] for r in ok if r.get(key) is not None]
            row[key + "_mean"] = round(statistics.fmean(vals), 2) if vals else None
        row["requests_detail"] = results
        for r in results:
            out.write(json.dumps({"kind": "request", "arm": name, "round": rnd, **r}) + "\n")
        out.flush()
        print(f"[{name} round {rnd}] {row['total_tok_s']} tok/s total over {len(ok)} chats "
              f"({wall:.1f} s wall); {row['rows_per_window']} rows/window, {row['ms_per_window']} ms/window; "
              f"MTP {row['mtp_accepted']}/{row['mtp_proposed']} ({row['mtp_pct']}%); slots "
              f"{row['batch_slots']}", flush=True)
        for err in errs:
            print(f"[{name}] {err['name']}: {err['error']}", flush=True)
        for wmsg in row["warnings"]:
            print(f"[{name}] engine said: {wmsg}", flush=True)
    except Exception as e:                        # noqa: BLE001 - one arm's failure is recorded, the run goes on
        row.update({"error": str(e)})
        print(f"[{name} round {rnd}] FAILED: {e}", flush=True)
    finally:
        stop_server(proc)
        try:
            slog.close()
        except OSError:
            pass
        time.sleep(args.arm_gap)
        body = health(args.port, 2.0)
        if body is not None:
            print(f"[{name}] WARNING: port {args.port} still answers after the stop ({body[:60]!r})", flush=True)
    out.write(json.dumps({k: v for k, v in row.items() if k != "requests_detail"}) + "\n")
    out.flush()
    return row


# ---- the tables
def fmt(v, spec="{}", dash="-"):
    return dash if v is None else format(v, spec)


def print_summary(rows: list[dict], arms: list[tuple[str, int, str]]) -> None:
    """The per-arm table and the wide-on-minus-wide-off comparison, medians over rounds."""
    by: dict = {}
    for row in rows:
        if row.get("kind") == "arm" and "error" not in row:
            by.setdefault((row["arm"], row["concurrency"], row["wide_window"]), []).append(row)

    def med(rs, key):
        vals = [r[key] for r in rs if r.get(key) is not None]
        return statistics.median(vals) if vals else None

    print("\nper-arm figures (median over rounds; tokens per check = the engine's avg rows per window):")
    print(f"{'arm':10s} {'rounds':>6s} {'total tok/s':>11s} {'a chat':>7s} {'engine':>7s} {'TTFT s':>7s} "
          f"{'rows/win':>8s} {'ms/win':>7s} {'MTP %':>6s} {'slots':>5s}")
    for name, n, wide in arms:
        rs = by.get((name, n, wide), [])
        if not rs:
            print(f"{name:10s} {'-':>6s}  (failed or not run)")
            continue
        print(f"{name:10s} {len(rs):6d} {fmt(med(rs, 'total_tok_s'), '11.1f')} "
              f"{fmt(med(rs, 'decode_client_mean'), '7.1f')} {fmt(med(rs, 'engine_decode_mean'), '7.1f')} "
              f"{fmt(med(rs, 'ttft_s_mean'), '7.2f')} {fmt(med(rs, 'rows_per_window'), '8.2f')} "
              f"{fmt(med(rs, 'ms_per_window'), '7.2f')} {fmt(med(rs, 'mtp_pct'), '6.1f')} "
              f"{fmt(med(rs, 'batch_slots'), '5.0f')}")
    print("\nwide window on vs off (median total tok/s, and what the window did):")
    for n in dict.fromkeys(n for _name, n, _w in arms):
        off = by.get((f"c{n}-off", n, "off"), [])
        on = by.get((f"c{n}-on", n, "on"), [])
        if not off or not on:
            continue
        a, b = med(off, "total_tok_s"), med(on, "total_tok_s")
        d = f"{b - a:+.1f} ({100.0 * (b - a) / a:+.1f}%)" if a and b else "-"
        print(f"  c{n}: off {fmt(a, '6.1f')}  on {fmt(b, '6.1f')}  {d} tok/s;   rows/window "
              f"{fmt(med(off, 'rows_per_window'), '5.2f')} -> {fmt(med(on, 'rows_per_window'), '5.2f')}; "
              f"slots {fmt(med(off, 'batch_slots'), '3.0f')} -> {fmt(med(on, 'batch_slots'), '3.0f')}; "
              f"MTP {fmt(med(off, 'mtp_pct'), '5.1f')}% -> {fmt(med(on, 'mtp_pct'), '5.1f')}%")


def on_term(_sig, _frm) -> None:
    """Ctrl-C / TERM: the server of the arm in flight goes down with the tool (the GPUs are never left held)."""
    stop_server(CUR.get("proc"))
    sys.exit(130)


# ---- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", nargs="?", default=None,
                    help=f"the server config to A/B (default: $XESTRATA_AB_CONFIG, else ../configs/"
                         f"{DEFAULT_CONFIG_NAME})")
    ap.add_argument("--conc", default="4,6,8", help="the concurrent chats of each arm, comma-separated (2..16)")
    ap.add_argument("--wide", default="off,on", help="the wide-window values of each arm, comma-separated "
                                                     "(off, on, auto)")
    ap.add_argument("--rounds", type=int, default=1, help="rounds over all arms (decode moves run to run: "
                                                          "more rounds, fairer medians)")
    ap.add_argument("--port", type=int, default=8098, help="the port the A/B server listens on (must be free)")
    ap.add_argument("--refuse-port", type=int, action="append", default=[],
                    help="a port that must be dead before the run starts (repeatable)")
    ap.add_argument("--max-new", type=int, default=512, help="tokens each request generates")
    ap.add_argument("--long-words", type=int, default=3000, help="words in each long prompt (a few thousand "
                                                                 "tokens; ab_engine.py's seeded vocab)")
    ap.add_argument("--ready-timeout", type=float, default=1800.0, help="seconds to wait for a server to load")
    ap.add_argument("--settle", type=float, default=8.0, help="seconds the engine log must be quiet after the "
                                                              "wave for its batch figures to be complete")
    ap.add_argument("--arm-gap", type=float, default=5.0, help="seconds after a server stops before the next arm")
    ap.add_argument("--log", default="wide_window_ab.jsonl", help="the jsonl record (one row per request, one "
                                                                  "per arm; appended)")
    ap.add_argument("--yes", action="store_true", help="do not ask before starting")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and check, start nothing")
    args = ap.parse_args()

    concs = []
    for s in args.conc.split(","):
        s = s.strip()
        if not s.isdigit() or not 2 <= int(s) <= 16:
            sys.exit(f"--conc: {s!r} is not a concurrency from 2 to 16")
        concs.append(int(s))
    wides = []
    for s in args.wide.split(","):
        s = s.strip().lower()
        if s not in ("off", "on", "auto"):
            sys.exit(f"--wide: {s!r} is not off, on or auto")
        wides.append(s)
    if args.rounds < 1:
        sys.exit("--rounds must be at least 1")

    config, base, rel, py, server = resolve_paths(args.config)
    arms = arm_order(concs, wides)
    pset = prompt_set(args.long_words)

    # concurrency above what the wide windows off allow: the server says so and uses the cap (serve/server.py's
    # parallel_cap), so the arm would not be the concurrency asked for - said here before the window starts.
    for name, n, wide in arms:
        if wide == "off" and n > 8:
            print(f"note: {name} - with the wide windows off the engine runs at most 8 requests together; "
                  f"c{n} would run as c8")

    print_plan(args, base, config, rel, py, server, arms, pset)

    bad = validate(base, config, py, server)
    problems = guardrail_problems(args, base, exe_names_of(base))
    if args.dry_run:
        print("\n--dry-run: nothing was started.")
        if bad:
            print("REFUSED (the files a run needs are not there):")
            for b in bad:
                print(f"  - {b}")
            return 2
        if problems:
            print("a real run would refuse right now (cleared when production is stopped):")
            for p in problems:
                print(f"  - {p}")
        else:
            print("guardrails are clear: no server answering, none running.")
        print(f"the single command (after production is stopped): python3 {Path(__file__).resolve()} "
              f"--conc {args.conc} --wide {args.wide} --rounds {args.rounds}")
        return 0
    if bad:
        print("REFUSED:")
        for b in bad:
            print(f"  - {b}")
        return 2
    if problems:
        print("REFUSED: another server owns the GPUs (or its port answers).  Stop it first (the run never "
              "stops a server it did not start):")
        for p in problems:
            print(f"  - {p}")
        return 3
    if not args.yes:
        print(f"\nThis starts {len(arms) * args.rounds} server rounds on port {args.port}, one arm at a time, "
              "and stops each when done.  It never touches a server it did not start.")
        if input("type run to start: ").strip() != "run":
            print("not started.")
            return 0

    lock = take_lock()
    signal.signal(signal.SIGINT, on_term)
    signal.signal(signal.SIGTERM, on_term)
    rows: list[dict] = []
    tmp_root = Path(tempfile.mkdtemp(prefix="wide_window_ab_"))
    try:
        with open(args.log, "a") as out:
            for rnd in range(args.rounds):
                order = arms if rnd % 2 == 0 else arms[::-1]
                for name, n, wide in order:
                    rows.append(run_arm(args, base, rel, py, server, name, n, wide, rnd, pset, out))
    finally:
        try:
            lock.unlink()
        except OSError:
            pass
    print_summary(rows, arms)
    print(f"\nrecords in {args.log}; this run's server and engine logs under {tmp_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
