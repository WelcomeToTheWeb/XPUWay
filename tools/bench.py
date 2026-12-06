#!/usr/bin/env python3
"""XPUWay speed bench: decode speed of a running server, saved where reboots don't wipe it.

Runs a fixed prompt set at 1, 2, 4 ... requests at once against an OpenAI-compatible server
(XPUWay router or server), and records each request's engine timings plus the whole batch's
throughput. Every run also saves the machine state (kernel, GPU driver, cards, the running
config and its engine binary), so two runs can be compared later with `compare`.

  tools/bench.py run   [--url URL] [--model NAME] [--label L] [--set SET] [--conc 1,2,4]
                       [--repeat R] [--sampled] [--max-tokens N] [--config ID] [--out DIR]
  tools/bench.py compare RUN_DIR RUN_DIR [...]
  tools/bench.py list

Prompt sets (all built in, nothing outside this file):
  probe  Q0-Q4 of .out/compare/probe.py: math questions answered in full (long reasoning,
         ~1-10K tokens each); answers checked. The 12-05 driver A/B used these.
  fixed  one explanation prompt, max 1024 tokens, ignore_eos: short, same length every time.
Greedy (temperature 0) by default; --sampled uses temperature 1, top_p 0.95, top_k 20, seed 11.

Numbers: per request "tok/s" = completion tokens / wall seconds; "engine" = predicted_n /
predicted_ms from the server's timings (decode only); TOTAL = all completion tokens / batch wall
time. Default output: ~/XPUWay/.out/bench/<date>-<time>-<label>/ (env.json, results.jsonl, summary.txt).
"""
import argparse, hashlib, json, os, platform, queue, re, subprocess, sys, threading, time, urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / ".out" / "bench"

PROBE = [
    ("How many positive integers n <= 1000 are divisible by 3 or by 5 but not by 15?", 401),
    ("What is the remainder when 7^2026 is divided by 1000?", pow(7, 2026, 1000)),
    ("What is the sum of all primes p < 200 with p congruent to 1 modulo 4?", None),
    ("In how many permutations of (1,2,3,4,5,6,7) are exactly two elements in their original position?", 924),
    ("How many ordered triples of positive integers (a,b,c) satisfy a < b < c and a + b + c = 40?", None),
]
_prime = lambda n: n > 1 and all(n % d for d in range(2, int(n ** .5) + 1))
PROBE[2] = (PROBE[2][0], sum(p for p in range(200) if _prime(p) and p % 4 == 1))
PROBE[4] = (PROBE[4][0], sum(a < b < 40 - a - b for a in range(1, 40) for b in range(1, 40)))
FIXED = "Explain how a B-tree insertion works, step by step, with a worked example and Python code."


def prompts(name):
    if name == "probe":
        return [{"name": f"Q{i}", "text": q + "\nEnd with a line 'ANSWER: <integer>'.", "want": a,
                 "max_tokens": 24576} for i, (q, a) in enumerate(PROBE)]
    if name == "fixed":
        return [{"name": f"F{i}", "text": FIXED, "want": None, "max_tokens": 1024, "ignore_eos": True}
                for i in range(4)]
    sys.exit(f"unknown set {name!r} (probe, fixed)")


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:
        return f"error: {e}"


def sha(path, n=16):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        return h.hexdigest()[:n]
    except OSError:
        return None


def environment(config):
    env = {"time": datetime.now().isoformat(timespec="seconds"), "host": platform.node(),
           "kernel": platform.release(), "cmdline": sh("cat /proc/cmdline"),
           "driver": sh("dpkg-query -W -f='${Package} ${Version}\\n' libze-intel-gpu1 intel-opencl-icd libze1 "
                        "intel-igc-core-2 libigc2 2>/dev/null"),
           "gpus": sh("lspci -nn | grep -iE 'vga|display'"),
           "xpuway_status": sh(f"{ROOT}/xpuway status"),
           "git": sh(f"git -C {ROOT} rev-parse --short HEAD")}
    if config:
        p = ROOT / "configs" / f"{config}.json"
        try:
            c = json.loads(p.read_text())
            env["config"] = {"id": config, "sha": sha(p), "exe": c.get("exe"), "exe_sha": sha(c.get("exe", "")),
                             "args": c.get("args"), "env": c.get("env"), "parallel": c.get("parallel"),
                             "gpu_pci": c.get("gpu_pci"), "layer_split": c.get("layer_split")}
        except Exception as e:
            env["config"] = {"id": config, "error": repr(e)}
    return env


def ask(url, model, p, sampled):
    body = {"model": model, "messages": [{"role": "user", "content": p["text"]}], "max_tokens": p["max_tokens"],
            "stream": False, **({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 11} if sampled
                                else {"temperature": 0, "top_p": 1, "seed": 0})}
    if p.get("ignore_eos"):
        body["ignore_eos"] = True
    r = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                               {"Content-Type": "application/json"})
    t0 = time.time()
    d = json.load(urllib.request.urlopen(r, timeout=3600))
    return d, time.time() - t0


def run(a):
    ps = prompts(a.set)
    label = a.label or a.set
    d = Path(a.out) if a.out else OUT / f"{datetime.now():%Y%m%d-%H%M%S}-{label}"
    d.mkdir(parents=True, exist_ok=True)
    env = environment(a.config)
    env["bench"] = {"url": a.url, "model": a.model, "label": label, "set": a.set, "conc": a.conc,
                    "repeat": a.repeat, "sampled": a.sampled}
    (d / "env.json").write_text(json.dumps(env, indent=1))
    res, summ = open(d / "results.jsonl", "a"), open(d / "summary.txt", "a")

    def say(s):
        print(s, flush=True)
        summ.write(s + "\n"); summ.flush()

    say(f"# {label}: kernel {env['kernel']}, set {a.set}, {'sampled' if a.sampled else 'greedy'}, model {a.model}"
        + (f", config {a.config} ({os.path.basename(os.path.dirname(os.path.dirname(env['config'].get('exe') or '')))})"
           if a.config and "exe" in env.get("config", {}) else ""))
    for n in a.conc:
        for rep in range(a.repeat):
            q = queue.Queue()
            for p in ps:
                if a.max_tokens:
                    p = {**p, "max_tokens": a.max_tokens}
                q.put(p)
            recs, errs = [], []

            def work():
                while True:
                    try:
                        p = q.get_nowait()
                    except queue.Empty:
                        return
                    try:
                        r, s = ask(a.url, a.model, p, a.sampled)
                    except Exception as e:
                        errs.append(f"{p['name']}: {e!r}")
                        continue
                    c = r["choices"][0]
                    m = c["message"]
                    body = m.get("content") or ""
                    t = r.get("timings") or {}
                    got = re.findall(r"ANSWER:\D{0,6}(-?\d+)", body)
                    recs.append({"label": label, "N": n, "rep": rep, "name": p["name"],
                                 "out": r.get("usage", {}).get("completion_tokens"), "s": round(s, 2),
                                 "finish": c.get("finish_reason"),
                                 "ok": (bool(got) and int(got[-1]) == p["want"]) if p["want"] is not None else None,
                                 "sha": hashlib.sha256(((m.get("reasoning_content") or "") + "\0" + body).encode()
                                                       ).hexdigest()[:16],
                                 "timings": {k: t.get(k) for k in ("prompt_n", "cache_n", "prompt_ms", "predicted_n",
                                                                   "predicted_ms", "draft_n", "draft_n_accepted")}})

            t0 = time.time()
            th = [threading.Thread(target=work) for _ in range(n)]
            [x.start() for x in th]
            [x.join() for x in th]
            wall = time.time() - t0
            for r in sorted(recs, key=lambda r: r["name"]):
                t = r["timings"]
                eng = t["predicted_n"] / t["predicted_ms"] * 1e3 if t.get("predicted_ms") else None
                acc = (f", draft {t['draft_n_accepted']}/{t['draft_n']}" if t.get("draft_n") else "")
                say(f"  N={n} r{rep} {r['name']}: {r['out']} tok in {r['s']} s = {r['out'] / r['s']:.1f} tok/s"
                    + (f" (engine {eng:.1f}{acc})" if eng else "")
                    + ("" if r["ok"] is None else " ok" if r["ok"] else " WRONG") + f" sha {r['sha']}")
                res.write(json.dumps(r) + "\n")
            for e in errs:
                say(f"  N={n} r{rep} FAILED {e}")
            tok = sum(r["out"] or 0 for r in recs)
            tot = {"label": label, "N": n, "rep": rep, "total": True, "tok": tok, "wall": round(wall, 2),
                   "tok_s": round(tok / wall, 1), "errors": len(errs)}
            res.write(json.dumps(tot) + "\n"); res.flush()
            say(f"N={n} r{rep} TOTAL {tok} tok in {wall:.1f} s = {tok / wall:.1f} tok/s"
                + (f" ({len(errs)} failed)" if errs else ""))
    say(f"# saved in {d}")


def load(d):
    d = Path(d)
    env = json.loads((d / "env.json").read_text())
    tot, per = {}, {}
    for line in open(d / "results.jsonl"):
        r = json.loads(line)
        if r.get("total"):
            tot.setdefault(r["N"], []).append(r["tok_s"])
        elif r["timings"].get("predicted_ms"):
            per.setdefault(r["N"], []).append(r["timings"]["predicted_n"] / r["timings"]["predicted_ms"] * 1e3)
    return env, tot, per


def compare(a):
    rows = [(d, *load(d)) for d in a.dirs]
    base = rows[0][2]
    for d, env, tot, per in rows:
        b = env.get("bench", {})
        print(f"{Path(d).name}: kernel {env['kernel']}, {b.get('set')}, "
              f"{'sampled' if b.get('sampled') else 'greedy'}, {env.get('config', {}).get('exe', '')}")
        for n in sorted(tot):
            t = sum(tot[n]) / len(tot[n])
            delta = (f"  {100 * (t / (sum(base[n]) / len(base[n])) - 1):+.1f}% vs first"
                     if n in base and d != rows[0][0] else "")
            e = per.get(n)
            print(f"  N={n}: TOTAL {t:.1f} tok/s (runs {', '.join(f'{x:.1f}' for x in tot[n])})"
                  + (f", engine per request mean {sum(e) / len(e):.1f}" if e else "") + delta)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", default="http://127.0.0.1:32123")
    r.add_argument("--model", default="WebAI-Max")
    r.add_argument("--label")
    r.add_argument("--set", default="probe")
    r.add_argument("--conc", default="1,2,4", type=lambda s: [int(x) for x in s.split(",")])
    r.add_argument("--repeat", type=int, default=1)
    r.add_argument("--sampled", action="store_true")
    r.add_argument("--max-tokens", type=int)
    r.add_argument("--config", help="config ID to record (exe, args, env)")
    r.add_argument("--out")
    c = sub.add_parser("compare")
    c.add_argument("dirs", nargs="+")
    sub.add_parser("list")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a)
    elif a.cmd == "compare":
        compare(a)
    else:
        for d in sorted(OUT.glob("*/env.json")):
            e = json.loads(d.read_text())
            print(d.parent.name, e["kernel"], e.get("config", {}).get("id", ""))


if __name__ == "__main__":
    main()
