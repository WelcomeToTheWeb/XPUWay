#!/usr/bin/env python3
"""Recover scratchpad scripts from Claude Code session transcripts (heredocs and Write calls).
usage: recover_scripts.py OUT_DIR [PATTERN]   -> OUT_DIR/<session8>/<name> (latest version), index.tsv"""
import glob, json, os, re, sys
out = sys.argv[1]; pat = re.compile(sys.argv[2]) if len(sys.argv) > 2 else None
proj = os.path.expanduser("~/.claude/projects/-home-webadmin-XPUWay")
HD = re.compile(r"cat\s*>\s*(\S+?)\s*<<-?\s*'?(\w+)'?\s*\n(.*?)\n\2\s*$", re.S | re.M)
index = []
for f in sorted(glob.glob(f"{proj}/*.jsonl"), key=os.path.getmtime):
    sess = os.path.basename(f)[:8]; got = {}
    for line in open(f):
        if "scratchpad" not in line: continue
        try: o = json.loads(line)
        except ValueError: continue
        c = (o.get("message") or {}).get("content")
        if not isinstance(c, list): continue
        for b in c:
            if b.get("type") != "tool_use": continue
            i = b.get("input") or {}; ts = o.get("timestamp", "")[:19]
            if b.get("name") == "Write" and "scratchpad" in i.get("file_path", ""):
                got[os.path.basename(i["file_path"])] = (ts, i.get("content", ""))
            elif b.get("name") == "Bash":
                for m in HD.finditer(i.get("command", "")):
                    path, body = m.group(1), m.group(3)
                    if "scratchpad" in path or path.startswith("$S/") or path.startswith("${S}/"):
                        got[os.path.basename(path)] = (ts, body + "\n")
    for name, (ts, body) in got.items():
        if pat and not pat.search(name): continue
        d = os.path.join(out, sess); os.makedirs(d, exist_ok=True)
        open(os.path.join(d, name), "w").write(body); index.append((sess, ts, name, len(body)))
with open(os.path.join(out, "index.tsv"), "w") as fh:
    for r in index: fh.write("\t".join(map(str, r)) + "\n")
print(len(index), "scripts")
