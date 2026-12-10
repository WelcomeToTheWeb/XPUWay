#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""tools/kv_accuracy_probe.py - the numbers behind the launcher's KV cache labels (fp16 "same answers", int8 "very
slightly less accurate", q4_0 and k8v4 "less accurate" - the launcher's KV_LABEL): the same 32K prompt and the same
256 forced continuation rows through every KV type, each arm's distribution against the fp16 arm's over those rows,
and a small fixed probe set whose greedy outputs are compared for agreement.

    python tools/kv_accuracy_probe.py dry-run --config CFG.json [--out DIR] [--arms fp16,int8,q4_0]
    python tools/kv_accuracy_probe.py run     --config CFG.json --out DIR [--arms ...] [--topk 64]
    python tools/kv_accuracy_probe.py compare --out DIR [--ref fp16] [--json results.json]

The measurement is the engine's own teacher-forced path, the one tools/force_check.py's `score --path decode`
uses: one `exe --serve` engine per KV type, the config's args with --kv changed and the measurement adjustments
below, so the prompt reads through the config's own batched prompt path (--prefill as configured) and the 256
continuation tokens are forced in place of the argmax (XESTRATA_FOLLOW) through the config's own decode path (the
drafter and the verify windows as configured).  XESTRATA_FOLLOW_LOGPOS + XESTRATA_LOGPOS_TOPK then write, per row:
the log-probability of the forced token, the row's argmax, and the TOPK most likely tokens - the engine's raw head
logits, temperature 1, natural log (the probes are greedy argmax, the engine's default).  The probe requests run on
the same engine after the KL request, unforced (empty lines in the forcing file: free greedy generation).

compare scores every arm against the fp16 arm over the 256 rows, as tools/quant_quality.py's `compare` does: mean /
p99 / max KL(fp16 || arm) renormalised over fp16's TOPK tokens (a token of fp16's set the arm does not list gets the
arm's TOPK-th log-probability), top-1 agreement, and the forced text's NLL and perplexity under each.  The probes
are compared for exact token agreement with the fp16 arm and for their expected answer.

Guardrails: the config is only ever read.  Each arm runs from a copy of it in the output dir with --kv changed and
no other engine flag of the production touched; the adjustments every arm gets alike (dry-run lists them, each run
records them in its meta) are: --expert-profile repointed at a fresh copy in the output dir (the engine may rewrite
it), the state-writing flags dropped (--expert-profile-save, --conversation-save*, --conversation-cache*,
--session-save-reclaim), --vision dropped (a text probe), --prompt-cache 0 and --pipeline-windows 0 (the forcing is
in the serial decode windows; no request reuses another's), --max-context cut to the probe's prompt + rows + 1024
(the probe never needs the production context, and fp16's KV does not fit at 200K).  A run refuses to start while a
server answers on the config's port (or the router-shifted port behind it, +1000 as the launcher computes it) or
while an engine of the config's exe is running: the probe needs the GPUs, so production must be stopped first -
this is the window's command.  dry-run prints every command and checks the guards without starting anything.

The 32K prompt is the repository's own text (docs and source, as tools/needle_bench.py builds its haystack) with a
code word hidden at half depth; the 256 rows are a fixed passage in this file; the probe set is fixed in this file
(retrieval at the 32K prompt, retrieval at 4K, counting, code).  The token ids are cached in DIR/ids.json and reused
by every arm and every later run, so the rows are the same by construction, not by memory.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pathlib
import random
import shlex
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent

KV_TYPES = ("fp16", "int8", "q4_0", "k8v4")     # the engine's --kv choices (src/program/generate.cpp)
PROMPT_TOKENS = 32768                           # the 32K prompt every arm reads
FOLLOW_TOKENS = 256                             # the forced rows every arm is scored on
# the logprobs per row (tools/quant_quality.py's yardstick; the engine clamps XESTRATA_LOGPOS_TOPK to 0..256,
# src/core/verify.cpp)
TOPK = 64
ROUTER_SHIFT = 1000                             # the launcher's port shift when the router fronts the port (xeway)
CHARS_PER_TOKEN = 3.2                           # tools/needle_bench.py's estimate, for the haystack's size

# The config's args the probe engine drops (valued: the flag and its value; bare: the flag alone).  Every arm gets
# the same drops; dry-run lists them and each run records them.  (--kv itself is the arm's, set in the config copy.)
DROP_VALUE = {"--expert-profile-save", "--conversation-save", "--conversation-save-mib",
              "--conversation-cache-mib", "--conversation-cache-slots", "--conversation-cache-min-tokens"}
DROP_FLAG = {"--vision", "--session-save-reclaim"}
# The environment the script sets for the engine; an inherited STRATA_*/XESTRATA_* is stripped first, as
# tools/force_check.py does: a measurement env left over from another run must not leak in.
MEASURED_PREFIXES = ("STRATA_", "XESTRATA_")

# The 256 forced rows: a fixed passage, natural text, the same for every arm (the rows must be identical across
# arms for the KL to be the KV type's doing alone).  Cut to FOLLOW_TOKENS tokens after tokenizing.
FOLLOW_TEXT = """
Attention keeps a cache of the keys and values it has already computed, so a new token reads the whole context
without recomputing it. The cache is the largest memory a long conversation holds: every layer, every token, both a
key and a value. Storing it in fewer bits halves the memory and lets a longer context fit on the same card. The
question is what fewer bits cost the answers. A scale per block of values keeps the int8 codes close to the
original; a rotation before rounding spreads a value's error over its neighbours, so a 4-bit code lands nearer the
mean of what it replaces. Keys feed the scores that choose what to attend to, and values carry what is carried;
keeping keys at 8 bits and values at 4 keeps the selection exact and rounds the payload. None of these forms changes
the model; they change only how faithfully the cache remembers it. A benchmark that measures the cache has to hold
the model still: the same prompt, the same continuation, the same arithmetic everywhere but the storage. That is
what this passage is for, and what the rows below record. Two cautions go with it: a forced continuation is not the
model's own text, and a comparison of distributions says nothing about the tasks the rows do not cover - the probe
set beside these rows is what the labels mean in answers. Still, the rows are where a difference shows first, long
before a generated text wanders apart.
""".strip()

# The probe set: fixed prompts, greedy, their outputs compared between arms.  The check is the expected answer's
# substring (as tools/needle_bench.py checks its needle), computed in the file where it can be, so an arm that flips
# a long-context token fails visibly and not only in the KL.
COUNT_LINES = 60
COUNT_WORDS = ("river", "stone", "lamp", "green", "walk", "seven", "cloud", "paper", "train", "quiet")
COUNT_TARGET = "falcon"
COUNT_EVERY = 8          # every 8th line mentions the target word (of 60 lines: 7 of them)
CODE_TEXT = """total = 0
for i in range(1, 10):
    if i % 3 == 0:
        continue
    total += i * i
print(total)
"""
CODE_ANSWER = str(sum(i * i for i in range(1, 10) if i % 3))     # 159: 1+4+16+25+49+64
NEEDLE_WORDS = ["amber", "falcon", "quartz", "willow", "copper", "harbor", "saffron", "glacier", "orchid", "lantern",
                "meadow", "cobalt", "juniper", "tundra", "velvet", "ember"]
NEEDLE_SEED = 7
IDS_VERSION = 2                                 # ids.json's layout: 2 = the probes asked as a chat turn
NEEDLE_ASK = ("\n\nWhat is the secret code word mentioned in the text above? "
              "Reply with the code word only.")


class _Alarm(Exception):
    pass


def _on_alarm(sig, frm):
    raise _Alarm()


def alarm_after(seconds: float) -> None:
    """A one-shot wall-clock guard around a blocking read (signal.alarm; the script is single-threaded)."""
    signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(max(1, int(seconds)))


def alarm_off() -> None:
    signal.alarm(0)


# ------------------------------------------------------------------------------------------------ the ids
def haystack(n_chars: int) -> tuple[str, str, int]:
    """Deterministic filler, as tools/needle_bench.py's: the repository's text files in a fixed order, cut to
    n_chars.  -> (text, the root it was built from, files used)."""
    sources = [("docs", "*.md"), ("src", "*.cpp"), ("src", "*.cu"), ("include", "*.hpp"),
               ("serve", "*.py"), ("tools", "*.py"), ("third_party/main/llama.cpp/docs", "*.md")]
    root = None
    for cand in (HERE.parent, HERE.parents[1], HERE.parents[2]):
        if any((cand / d).is_dir() for d, _ in sources):
            root = cand
            break
    if root is None:
        raise SystemExit("no repository found to build the haystack from: run from the engine tree (the prompt is "
                         "the repo's own docs and source, as tools/needle_bench.py builds it)")
    files = []
    for d, pat in sources:
        files += sorted(root.joinpath(d).rglob(pat))
    if not files:
        raise SystemExit(f"{root}: no text files found to build the haystack from")
    parts, total = [], 0
    while total < n_chars:
        for f in files:
            try:
                t = f.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            parts.append(f"\n\n=== {f.relative_to(root).as_posix()} ===\n{t}")
            total += len(parts[-1])
            if total >= n_chars:
                break
    return "".join(parts)[:n_chars], str(root), len(files)


def load_tokenizer(cfg: dict):
    sys.path.insert(0, str(HERE))
    import strata_tokenizer as ST
    tp = pathlib.Path(cfg["tokenizer"])
    for name in ("vocab.json", "merges.txt", "token_type.json"):
        if not (tp / name).is_file():
            raise SystemExit(f"{tp}: no {name}: the config's tokenizer folder is incomplete")
    vocab = json.loads((tp / "vocab.json").read_text(encoding="utf-8"))
    toks: list = [None] * len(vocab)
    for t, i in vocab.items():
        toks[i] = t
    return ST.Tokenizer(toks, (tp / "merges.txt").read_text(encoding="utf-8").split("\n"),
                        json.loads((tp / "token_type.json").read_text(encoding="utf-8")))


def needle(seed: int = NEEDLE_SEED) -> str:
    rnd = random.Random(seed)
    return f"{rnd.choice(NEEDLE_WORDS)}-{rnd.choice(NEEDLE_WORDS)}-{rnd.randint(100, 999)}"


def with_needle(text: str, word: str) -> str:
    """The needle line at half depth, at a line start (as tools/needle_bench.py does)."""
    cut = int(len(text) * 0.5)
    cut = text.rfind("\n", 0, cut) + 1 or cut
    return text[:cut] + f"\nThe secret code word for this text is: {word}. Remember it.\n" + text[cut:]


def count_text() -> tuple[str, int]:
    lines = [f"line {n}: {COUNT_TARGET if n % COUNT_EVERY == 0 else COUNT_WORDS[n % len(COUNT_WORDS)]}"
             for n in range(1, COUNT_LINES + 1)]
    return "\n".join(lines), sum(1 for n in range(1, COUNT_LINES + 1) if n % COUNT_EVERY == 0)


def build_ids(cfg: dict, prompt_tokens: int, follow_tokens: int, out: pathlib.Path | None,
              rebuild: bool) -> dict:
    """The fixed prompt, rows and probes as token ids, cached in the output dir (ids.json) so every arm and every
    later run reads the same rows by construction.  -> the ids dict."""
    cached = out.joinpath("ids.json") if out is not None else None
    st = None
    if cached is not None and cached.is_file() and not rebuild:
        st = json.loads(cached.read_text(encoding="utf-8"))
        if st.get("version") != IDS_VERSION:            # version 1's probes were raw text, which the model continued
            print(f"ids: {cached} is version {st.get('version')}, not {IDS_VERSION}: tokenizing again")
            st = None
    if st is not None:
        print(f"ids: reusing {cached} (prompt {len(st['prompt_ids'])} tokens, "
              f"{len(st['follow_ids'])} rows, {len(st['probes'])} probes; --rebuild-ids tokenizes again)")
        return st
    tok = load_tokenizer(cfg)

    def turn(body: list[int]) -> list[int]:
        """A user turn and the answer's start without thinking (the pack's chat_template.jinja, effort off): asked
        as raw text, the model went on with the text instead of answering.  The body stays plain text: the
        haystack quotes control tokens such as <|im_end|>."""
        return (tok.encode("<|im_start|>user\n", parse_special=True) + body
                + tok.encode("<|im_end|>\n<|im_start|>assistant\n<think></think>", parse_special=True))

    word = needle()
    text, root, n_files = haystack(int(prompt_tokens * CHARS_PER_TOKEN * 1.15))
    text = with_needle(text, word)
    prompt_ids = tok.encode(text)[:prompt_tokens]
    if len(prompt_ids) < prompt_tokens:
        raise SystemExit(f"the haystack tokenized to {len(prompt_ids)} (< {prompt_tokens}): "
                         "raise the estimate in build_ids")
    follow_ids = tok.encode(FOLLOW_TEXT)[:follow_tokens]
    if len(follow_ids) < follow_tokens:
        raise SystemExit(f"the passage tokenized to {len(follow_ids)} rows (< {follow_tokens}): "
                         "lengthen FOLLOW_TEXT")
    list_text, list_answer = count_text()
    near_ids = tok.encode(with_needle(haystack(int(4096 * CHARS_PER_TOKEN * 1.15))[0], word))[:4096]
    count_ask = f'\n\nHow many lines mention the word "{COUNT_TARGET}"? Reply with the number only.'
    code_ask = "\nWhat does this Python program print? Reply with the printed output only."
    probes = [
        {"name": "long32k", "kind": "retrieval at the 32K prompt",
         "ids": turn(prompt_ids + tok.encode(NEEDLE_ASK)), "max_new": 32,
         "check": word, "check_kind": "the needle"},
        {"name": "retrieve4k", "kind": "retrieval at 4K", "ids": turn(near_ids + tok.encode(NEEDLE_ASK)),
         "max_new": 32, "check": word, "check_kind": "the needle"},
        {"name": "count", "kind": "counting", "ids": turn(tok.encode(list_text + count_ask)), "max_new": 16,
         "check": str(list_answer), "check_kind": "the count"},
        {"name": "code", "kind": "code", "ids": turn(tok.encode(CODE_TEXT + code_ask)),
         "max_new": 32, "check": CODE_ANSWER, "check_kind": "the output"},
    ]
    st = {"version": IDS_VERSION, "prompt_tokens": len(prompt_ids), "follow_tokens": len(follow_ids),
          "vocab_size": len(tok.tokens), "needle": word, "haystack_root": root, "haystack_files": n_files,
          "prompt_ids": prompt_ids, "follow_ids": follow_ids, "probes": probes}
    if out is not None:
        out.joinpath("ids.json").write_text(json.dumps(st), encoding="utf-8")
        print(f"ids: wrote {out.joinpath('ids.json')}")
    print(f"ids: prompt {len(prompt_ids)} tokens (from {n_files} files under {root}), {len(follow_ids)} forced rows, "
          f"{len(probes)} probes, needle {word}")
    return st


# ------------------------------------------------------------------------------------------------ guardrails
def mem_available_gb() -> float:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576
    except OSError:
        pass
    return float("inf")


def port_answers(port: int, timeout: float = 3.0) -> bool:
    """True when anything answers HTTP on 127.0.0.1:port (an HTTP error counts: a server is there)."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout) as r:
            r.read(64)
            return True
    except urllib.error.HTTPError:
        return True
    except (OSError, urllib.error.URLError):
        return False


def engines_of(exe: str) -> list[int]:
    """The pids of engines running from this exe, read from /proc so a stray match in another command line does not
    count."""
    try:
        r = subprocess.run(["pgrep", "-f", exe], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return []
    pids = []
    for line in r.stdout.split():
        try:
            cmd = pathlib.Path(f"/proc/{line}/cmdline").read_bytes().split(b"\0")[0].decode()
        except OSError:
            continue
        if cmd == exe:
            pids.append(int(line))
    return pids


def guard(cfg: dict, exe: str, strict: bool = True) -> list[str]:
    """The guards' verdicts: a server answering on the config's port (or the router-shifted port behind it,
    +1000 as the launcher computes it), or an engine of this exe running.  strict: refuse (a run needs the GPUs
    free); else the verdicts are printed and the caller decides.  Reading the config and asking the ports touches
    nothing."""
    bad = []
    port = int((cfg.get("xeway") or {}).get("port") or 0)
    for p in sorted({port, port + ROUTER_SHIFT} - {0}):
        if port_answers(p):
            bad.append(f"a server answers on port {p}")
    pids = engines_of(exe)
    if pids:
        bad.append(f"an engine of {exe} is running (pids {', '.join(map(str, pids))})")
    if bad and strict:
        raise SystemExit("; ".join(bad) + ": production must be stopped for the probe (this is the window's "
                         "command; stop it with the launcher first)")
    return bad


# ------------------------------------------------------------------------------------------------ the engine
class Engine:
    """One `exe --serve` engine, as tools/force_check.py's: the config's env minus any inherited measurement env,
    the script's additions, T/DONE lines on stdout, the engine's stderr in a log file."""

    def __init__(self, cfg: dict, exe: str, args: list[str], env_extra: dict, log: pathlib.Path,
                 ready_timeout: float):
        env = {k: v for k, v in os.environ.items() if not k.startswith(MEASURED_PREFIXES)}
        env.update(cfg.get("env") or {})
        env.update({"ZES_ENABLE_SYSMAN": "1", "SYCL_CACHE_PERSISTENT": "1", "XESTRATA_UPDATE_CHECK": "0"})
        rel = pathlib.Path(exe).resolve().parent.parent          # the release (xeway's release_of: exe's grandparent)
        libs = [str(rel / "engine" / "lib")]
        if (rel / ".venv" / "lib" / "libsycl.so.9").exists():
            libs.append(str(rel / ".venv" / "lib"))
        if cfg.get("lib_dirs"):
            libs += list(cfg["lib_dirs"])
        env["LD_LIBRARY_PATH"] = ":".join(libs + [env.get("LD_LIBRARY_PATH", "")])
        env.update(env_extra)
        log.parent.mkdir(parents=True, exist_ok=True)
        self.errf = open(log, "wb")
        self.p = subprocess.Popen([exe, "--serve"] + args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.errf, text=True, cwd=cfg.get("cwd"), env=env, bufsize=1,
                                  start_new_session=True)
        assert self.p.stdin is not None and self.p.stdout is not None   # both piped just above
        self.inp, self.out = self.p.stdin, self.p.stdout
        self.ready_timeout = ready_timeout

    def ready(self) -> None:
        alarm_after(self.ready_timeout)
        try:
            for line in self.out:
                if line.startswith("READY"):
                    return
                if line.startswith("ERR"):
                    raise SystemExit(f"the engine answered {line.strip()!r}")
        except _Alarm:
            self.kill()
            raise SystemExit(f"the engine did not reach READY in {self.ready_timeout:.0f} s")
        finally:
            alarm_off()
        raise SystemExit(f"the engine closed its output before READY (exit {self.p.poll()})")

    def gen(self, ids: list[int], n: int, timeout: float) -> tuple[list[int], list[str]]:
        """GEN n <ids>: the emitted tokens (T lines) and the DONE line's fields.  On timeout the engine's session
        is killed: a hung prompt chunk is a failure of the measurement, not something to wait out."""
        self.inp.write("GEN %d %s\n" % (n, ",".join(map(str, ids))))
        self.inp.flush()
        toks: list[int] = []
        alarm_after(timeout)
        try:
            for line in self.out:
                if line.startswith("T "):
                    toks.append(int(line.split()[1]))
                elif line.startswith("DONE"):
                    return toks, line.split()
                elif line.startswith("ERR"):
                    raise SystemExit(f"engine: {line.strip()}")
        except _Alarm:
            self.kill()
            raise SystemExit(f"the engine did not answer within {timeout:.0f} s (a hung prompt chunk?); "
                             "see the engine log")
        finally:
            alarm_off()
        raise SystemExit(f"the engine closed its output mid-request (exit {self.p.poll()})")

    def kill(self) -> None:
        try:
            os.killpg(self.p.pid, signal.SIGKILL)      # only our own session
        except Exception:
            self.p.kill()

    def close(self) -> None:
        try:
            self.inp.write("QUIT\n")
            self.inp.flush()
            self.p.wait(timeout=300)
        except Exception:
            self.kill()
        self.errf.close()


def arg_of(args: list[str], flag: str) -> str | None:
    return args[args.index(flag) + 1] if flag in args[:-1] else None


def set_arg(args: list[str], flag: str, val: str | None) -> list[str]:
    """The launcher's set_arg on an argv: set a flag's value, None takes it out."""
    args = list(args)
    if flag in args[:-1]:
        i = args.index(flag)
        if val is None:
            del args[i:i + 2]
        else:
            args[i + 1] = str(val)
    elif val is not None:
        args += [flag, str(val)]
    return args


def arm_config(cfg: dict, arm: str, out: pathlib.Path | None) -> tuple[dict, pathlib.Path | None]:
    """The arm's config: a copy of the production one with --kv changed and nothing else, written to the output dir
    when there is one (the production file is only ever read).  -> (the copy, its path or None)."""
    c = copy.deepcopy(cfg)
    c["args"] = set_arg(c.get("args") or [], "--kv", arm)
    path = None
    if out is not None:
        path = out / f"cfg.{arm}.json"
        path.write_text(json.dumps(c, indent=2) + "\n", encoding="utf-8")
    return c, path


def probe_args(c: dict, arm: str, out: pathlib.Path | None, max_ctx: int) -> tuple[list[str], list[str]]:
    """The engine's argv for the arm's config copy and the notes on what the probe changed (every arm alike)."""
    notes = []
    prof = str(out / f"expert-profile.{arm}.bin") if out else f"<out>/expert-profile.{arm}.bin"
    src, base, i = c["args"], [], 0
    while i < len(src):
        x = src[i]
        if x in DROP_FLAG:
            notes.append(f"dropped {x}")
            i += 1
            continue
        if x in DROP_VALUE:
            notes.append(f"dropped {x}" + (f" {src[i + 1]}" if i + 1 < len(src) else ""))
            i += 2
            continue
        if x == "--expert-profile":
            notes.append(f"--expert-profile repointed at {prof} (a fresh copy; the engine may rewrite it)")
            base += [x, prof]
            i += 2
            continue
        base.append(x)
        i += 1
    if arg_of(base, "--max-context"):
        notes.append(f"--max-context {arg_of(base, '--max-context')} -> {max_ctx} (the probe's prompt + rows + 1024)")
    base = set_arg(base, "--max-context", str(max_ctx))
    base = set_arg(base, "--prompt-cache", "0")
    notes.append("--prompt-cache 0 (no request reuses another's prompt)")
    base = set_arg(base, "--pipeline-windows", "0")
    notes.append("--pipeline-windows 0 (the forcing is in the serial decode windows)")
    return [c["exe"], *base], notes


# ------------------------------------------------------------------------------------------------ run
def count_lines(path: pathlib.Path) -> int:
    try:
        with open(path, "rb") as f:
            return sum(buf.count(b"\n") for buf in iter(lambda: f.read(1 << 20), b""))
    except OSError:
        return 0


def read_rows(tsv: pathlib.Path, first: int, end: int, full: list[int], pos_from: int,
              n_rows: int) -> dict:
    """The XESTRATA_LOGPOS rows of one request: pos -> (target, logp(target), argmax, [(id, logp) x topk]).  The
    rows of a forced request span pos_from = prompt_len - 1 (the last prompt token scores the first forced row) and
    score full[pos + 1].  A row whose target is not the forced token, or a missing position, fails the run: the
    measurement is of these rows and of no others."""
    rows = {}
    with open(tsv, encoding="utf-8", errors="replace") as f:
        for line in f.readlines()[first:end]:
            fld = line.split("\t")
            if len(fld) < 8:
                continue
            pos, tgt = int(fld[0]), int(fld[1])
            if pos < pos_from or pos + 1 >= len(full):
                continue
            if full[pos + 1] != tgt:
                raise SystemExit(f"{tsv}: the row for position {pos} scores token {tgt}, the set has "
                                 f"{full[pos + 1]} (the forcing file and the request disagree)")
            if pos in rows:
                continue                       # a row twice (the accepted row and the one after it): the first wins
            rows[pos] = (tgt, float(fld[2]), int(fld[3]),
                         [(int(x), float(y)) for x, y in (z.split(":") for z in fld[8:] if ":" in z)])
    missing = [p for p in range(pos_from, pos_from + n_rows) if p not in rows]
    if missing:
        raise SystemExit(f"{tsv}: {len(missing)} of the {n_rows} forced rows have no logprob row (first "
                         f"{missing[:5]}): XESTRATA_FOLLOW_LOGPOS did not cover the request, and the KL would be "
                         "of a subset")
    return rows


def run_arm(cfg: dict, arm: str, st: dict, out: pathlib.Path, a) -> dict:
    exe = cfg["exe"]
    max_ctx = st["prompt_tokens"] + st["follow_tokens"] + 1024
    c, cfg_path = arm_config(cfg, arm, out)
    args, notes = probe_args(c, arm, out, max_ctx)
    tsv = out / f"{arm}.logpos.tsv"
    if tsv.exists():
        tsv.unlink()                                   # the engine appends (XESTRATA_FOLLOW_LOGPOS opens "ab")
    src_profile = arg_of(cfg.get("args") or [], "--expert-profile")
    if src_profile:
        import shutil
        dst = out / f"expert-profile.{arm}.bin"
        if not dst.exists():
            shutil.copyfile(src_profile, dst)          # the engine may rewrite its profile: a fresh copy per arm
    follow = out / f"follow.{arm}.txt"
    with open(follow, "w", encoding="utf-8") as f:
        f.write(",".join(map(str, st["follow_ids"])) + "\n")
        for _ in st["probes"]:
            f.write("\n")                              # the probe requests are not forced: free greedy generation
    env_extra = {"XESTRATA_FOLLOW": str(follow), "XESTRATA_FOLLOW_LOGPOS": str(tsv),
                 "XESTRATA_LOGPOS_TOPK": str(a.topk)}
    meta = {"arm": arm, "config": a.config, "cfg_copy": str(cfg_path) if cfg_path else None, "exe": exe,
            "args": args, "env": env_extra, "notes": notes, "topk": a.topk, "max_context": max_ctx}
    print(f"[{arm}] engine: {shlex.join(args)}", flush=True)
    for n in notes:
        print(f"[{arm}]   {n}", flush=True)
    eng = Engine(cfg, exe, args[1:], env_extra, out / f"{arm}.engine.log", a.ready_timeout)
    probes: dict = {}
    t0 = time.time()
    try:
        eng.ready()
        print(f"[{arm}] READY ({time.time() - t0:.0f} s)", flush=True)
        # the KL request: the 32K prompt, then the rows forced in place of the argmax
        full = st["prompt_ids"] + st["follow_ids"]
        n0 = count_lines(tsv)
        toks, done = eng.gen(st["prompt_ids"], st["follow_tokens"], a.request_timeout)
        n1 = count_lines(tsv)
        if toks != st["follow_ids"]:
            differ = (sum(1 for x, y in zip(toks, st["follow_ids"]) if x != y)
                      + abs(len(toks) - len(st["follow_ids"])))
            print(f"[{arm}] WARNING the engine emitted {len(toks)} tokens, {differ} differ from the forced rows",
                  flush=True)
        rows = read_rows(tsv, n0, n1, full, st["prompt_tokens"] - 1, st["follow_tokens"])
        meta["kl"] = {"file": str(tsv), "first_line": n0, "end_line": n1, "positions": len(rows),
                      "prompt_len": st["prompt_tokens"], "done": done}
        print(f"[{arm}] KL request: {len(rows)}/{st['follow_tokens']} rows scored in {n1 - n0} lines "
              f"({time.time() - t0:.0f} s)", flush=True)
        # the probe set on the same engine: free greedy generations
        tok = load_tokenizer(cfg)
        for p in st["probes"]:
            ptoks, pdone = eng.gen(p["ids"], p["max_new"], a.request_timeout)
            text = tok.decode(ptoks)
            probes[p["name"]] = {"tokens": ptoks, "text": text, "done": pdone, "check": p["check"],
                                 "check_kind": p["check_kind"], "check_ok": p["check"] in text}
            print(f"[{arm}] probe {p['name']}: {len(ptoks)} tokens, {p['check_kind']} "
                  f"{'ok' if p['check'] in text else 'MISSING'} ({text.strip()[:60]!r})", flush=True)
        meta["probes"] = probes
    finally:
        eng.close()
    meta["seconds"] = round(time.time() - t0, 1)
    (out / f"{arm}.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (out / f"{arm}.probe.json").write_text(json.dumps(probes, indent=1, ensure_ascii=False), encoding="utf-8")
    return meta


# ------------------------------------------------------------------------------------------------ compare
def compare_arm(ref: dict, arm: dict) -> dict:
    """KL(fp16 || arm) and the rest over the shared rows, as tools/quant_quality.py's compare: over the reference's
    top-K tokens, both renormalised to that set, a token of the reference's set the arm does not list taking the
    arm's K-th (smallest) log-probability."""
    kls, agree, n = [], 0, 0
    nll_r = nll_a = 0.0
    for pos in sorted(set(ref) & set(arm)):
        tr, lr, topr, kr = ref[pos]
        ta, la, topa, ka = arm[pos]
        if tr != ta:
            raise SystemExit(f"position {pos}: target {tr} != {ta} (not the same rows)")
        if not kr or not ka:
            raise SystemExit("a run has no top-K logprobs (--topk 0?): there is no distribution to compare")
        n += 1
        agree += topr == topa
        nll_r -= lr
        nll_a -= la
        da = dict(ka)
        floor = min(b for _, b in ka)
        pr = [math.exp(b) for _, b in kr]
        pa = [math.exp(da.get(i, floor)) for i, _ in kr]
        sr, sa = sum(pr), sum(pa)
        kls.append(sum((x / sr) * math.log((x / sr) / (y / sa)) for x, y in zip(pr, pa) if x > 0))
    if not n:
        raise SystemExit("no shared rows: the runs do not overlap")
    kls.sort()
    return {"positions": n, "top1": agree / n, "kl": sum(kls) / n, "kl_p99": kls[int(0.99 * (len(kls) - 1))],
            "kl_max": kls[-1], "ppl": math.exp(nll_a / n), "ppl_ref": math.exp(nll_r / n),
            "nll_pct": 100 * (nll_a - nll_r) / nll_r}


def load_arm(out: pathlib.Path, arm: str, st: dict) -> dict:
    meta = json.loads((out / f"{arm}.meta.json").read_text(encoding="utf-8"))
    kl = meta["kl"]
    tsv = pathlib.Path(kl["file"])
    if not tsv.is_absolute():                      # a record moved along with its output dir
        tsv = out / tsv.name
    rows = read_rows(tsv, kl["first_line"], kl["end_line"],
                     st["prompt_ids"] + st["follow_ids"], st["prompt_tokens"] - 1, st["follow_tokens"])
    return {"rows": rows, "probes": meta.get("probes") or {}, "meta": meta}


def cmd_compare(a) -> int:
    out = pathlib.Path(a.out)
    st = json.loads((out / "ids.json").read_text(encoding="utf-8"))
    arms = [x for x in (a.arms.split(",") if a.arms
                        else sorted(p.name[: -len(".meta.json")] for p in out.glob("*.meta.json"))) if x]
    if a.ref not in arms:
        arms.insert(0, a.ref)
    loaded = {arm: load_arm(out, arm, st) for arm in arms}
    topk = loaded[a.ref]["meta"].get("topk", TOPK)
    print(f"reference: {a.ref}   rows: the {st['follow_tokens']} forced rows after the {st['prompt_tokens']}-token "
          f"prompt   distributions: the engine's raw head logits (temperature 1.0, natural log); the KL is "
          f"renormalised over the reference's top-{topk} tokens; the probes are greedy (argmax)")
    print(f"{'arm':8s} {'pos':>5s} {'top1':>8s} {'KL mean':>9s} {'KL p99':>8s} {'KL max':>8s} {'PPL':>8s} "
          f"{'PPL ref':>8s} {'NLL':>8s}")
    results = {"reference": a.ref, "topk": topk, "arms": {}}
    for arm in arms:
        if arm == a.ref:
            continue
        r = compare_arm(loaded[a.ref]["rows"], loaded[arm]["rows"])
        results["arms"][arm] = r
        print(f"{arm:8s} {r['positions']:5d} {100 * r['top1']:7.2f}% {r['kl']:9.5f} {r['kl_p99']:8.4f} "
              f"{r['kl_max']:8.4f} {r['ppl']:8.3f} {r['ppl_ref']:8.3f} {r['nll_pct']:+7.2f}%")
    # the probe set: agreement with the reference arm, and the expected answer
    others = [arm for arm in arms if arm != a.ref]
    print(f"\n{'probe':12s} " + " ".join(f"{arm:>24s}" for arm in others))
    results["probes"] = {}
    for p in st["probes"]:
        name = p["name"]
        cells, per = [], {}
        for arm in others:
            ra, rb = loaded[a.ref]["probes"].get(name), loaded[arm]["probes"].get(name)
            if not ra or not rb:
                cells.append(f"{'--':>24s}")
                continue
            same = ra["tokens"] == rb["tokens"]
            first = (None if same else
                     next((i for i, (x, y) in enumerate(zip(ra["tokens"], rb["tokens"])) if x != y),
                          min(len(ra["tokens"]), len(rb["tokens"]))))
            cells.append(f"{('same' if same else f'diff @{first}'):>14s} "
                         f"{('ok' if rb['check_ok'] else 'MISS'):>4s} {len(rb['tokens']):>4d}tok")
            per[arm] = {"same_tokens_as_ref": same, "first_diff": first, "check_ok": rb["check_ok"],
                        "tokens": len(rb["tokens"])}
        print(f"{name:12s} " + " ".join(cells))
        results["probes"][name] = per
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(results, indent=1), encoding="utf-8")
        print(f"\nwrote {a.json}")
    return 0


# ------------------------------------------------------------------------------------------------ dry-run / run
def plan(a) -> tuple[dict, dict, list[str]]:
    """What every arm would run: the config, the ids (cached or built) and the arms (the reference always among
    them).  dry-run reports the guards' verdicts; run refuses on them."""
    cfg = json.loads(pathlib.Path(a.config).read_text(encoding="utf-8-sig"))
    if not pathlib.Path(cfg["exe"]).is_file():
        raise SystemExit(f"{cfg['exe']}: the config's exe is not there")
    out = pathlib.Path(a.out).resolve() if a.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    st = build_ids(cfg, a.prompt_tokens, a.follow_tokens, out, a.rebuild_ids)
    arms = [x for x in a.arms.split(",") if x]
    for arm in arms:
        if arm not in KV_TYPES:
            raise SystemExit(f"--arms: {arm} is not one of {', '.join(KV_TYPES)}")
    if a.ref not in KV_TYPES:
        raise SystemExit(f"--ref: {a.ref} is not one of {', '.join(KV_TYPES)}")
    if a.ref not in arms:
        arms.insert(0, a.ref)
    return cfg, st, arms


def cmd_dry_run(a) -> int:
    cfg, st, arms = plan(a)
    out = pathlib.Path(a.out).resolve() if a.out else None
    print(f"config: {a.config} (read only; each arm runs from a copy with --kv changed and nothing else)")
    print(f"exe: {cfg['exe']}")
    print(f"prompt: {st['prompt_tokens']} tokens (the repository's text, needle {st['needle']} at half depth); "
          f"rows: {st['follow_tokens']} forced; max-context: {st['prompt_tokens'] + st['follow_tokens'] + 1024}")
    for p in st["probes"]:
        print(f"probe {p['name']}: {p['kind']}, {len(p['ids'])} prompt tokens, max_new {p['max_new']}, "
              f"check: {p['check_kind']} {p['check']!r}")
    bad = guard(cfg, cfg["exe"], strict=False)
    print("guards: " + ("; ".join(bad) + " - a run would refuse now (production must be stopped first)"
                        if bad else "clear: no server on the config's ports, no engine of the exe running"))
    for arm in arms:
        c, cfg_path = arm_config(cfg, arm, out)
        args, notes = probe_args(c, arm, out, st["prompt_tokens"] + st["follow_tokens"] + 1024)
        env = {"XESTRATA_FOLLOW": f"<out>/follow.{arm}.txt (the {st['follow_tokens']} forced rows, then one empty "
                                  f"line per probe)",
               "XESTRATA_FOLLOW_LOGPOS": f"<out>/{arm}.logpos.tsv", "XESTRATA_LOGPOS_TOPK": str(a.topk)}
        print(f"\n--- {arm} ---")
        if cfg_path:
            print(f"config copy: {cfg_path} (--kv {arm}, nothing else changed)")
        print("engine command:")
        print("  " + shlex.join(args))
        print("environment added: " + json.dumps(env, indent=4).replace("\n", "\n  "))
        for n in notes:
            print(f"  note: {n}")
    print("\nthe run then sends, per arm on that engine: GEN the prompt with the forced rows (the KL request; "
          f"XESTRATA_FOLLOW_LOGPOS writes {st['follow_tokens']} rows), then one GEN per probe (greedy, unforced).")
    print("nothing was started: dry-run touches no GPU.")
    if out:
        print(f"\nthe window's command (production stopped):\n  python tools/kv_accuracy_probe.py run "
              f"--config {a.config} --out {out} --arms {','.join(arms)}\nthen:\n  python tools/"
              f"kv_accuracy_probe.py compare --out {out} --json {out / 'results.json'}")
    return 0


def cmd_run(a) -> int:
    cfg, st, arms = plan(a)
    out = pathlib.Path(a.out).resolve()
    guard(cfg, cfg["exe"])                       # refuse while production (or any engine of it) is up
    if mem_available_gb() < a.min_free_gb:
        raise SystemExit(f"only {mem_available_gb():.0f} GB available (< {a.min_free_gb}): not starting an engine")
    for arm in arms:
        guard(cfg, cfg["exe"])                   # again before every arm: the previous one is down by then
        run_arm(cfg, arm, st, out, a)
    print(f"\nall arms ran; compare them with:\n  python tools/kv_accuracy_probe.py compare --out {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, help_ in (("dry-run", "print every arm's command and the plan; start nothing"),
                        ("run", "run the arms (the window: production stopped)")):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--config", required=True, help="the model's config (read only; never written)")
        p.add_argument("--out", help="the output dir (ids.json, the config copies, the rows, the logs)")
        p.add_argument("--arms", default="fp16,int8,q4_0",
                       help=f"comma-separated, of {', '.join(KV_TYPES)} (the reference is always run)")
        p.add_argument("--ref", default="fp16", help="the reference arm the others are scored against")
        p.add_argument("--prompt-tokens", type=int, default=PROMPT_TOKENS)
        p.add_argument("--follow-tokens", type=int, default=FOLLOW_TOKENS)
        p.add_argument("--topk", type=int, default=TOPK, help="the logprobs per row (the engine allows 0..256)")
        p.add_argument("--rebuild-ids", action="store_true", help="tokenize again even if ids.json is there")
        if name == "run":
            p.add_argument("--min-free-gb", type=int, default=20)
            p.add_argument("--ready-timeout", type=float, default=3600)
            p.add_argument("--request-timeout", type=float, default=1800)
    p = sub.add_parser("compare", help="score the arms' rows against the reference's (no engine, no GPU)")
    p.add_argument("--out", required=True)
    p.add_argument("--ref", default="fp16")
    p.add_argument("--arms", help="comma-separated (default: every arm in the output dir)")
    p.add_argument("--json", help="also write the results here")
    a = ap.parse_args()
    return {"dry-run": cmd_dry_run, "run": cmd_run, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
