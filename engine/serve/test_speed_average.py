# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""The run average of the speed figures (community patch: keinebenutzer/STRATA-average-patch, MIT, made against
v0.1.55 c62d5e3a; ported by hand).

The Monitor tab's Decode and Prefill figures (XPUWay: the Overview's summary row, serve/web/dashboard.js renderKpis)
give the token-weighted average of the run: tokens over the run's milliseconds, so a short request does not outweigh
a long one, never the last request's speed.  Live values stay live.  This file runs the browser code the way a page
would (a few lines of node, no browser, no network) and checks that what was added is display only.
"""
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

WEB = Path(__file__).resolve().parent / "web"
NODE = shutil.which("node")


def run_node(source: str) -> object:
    done = subprocess.run([NODE or "node", "-e", source], capture_output=True, text=True, timeout=60, check=True)
    return json.loads(done.stdout)


def function_source(text: str, name: str) -> str:
    """One function of a browser script, by its opening line to its closing brace in column 0."""
    start = text.index(f"function {name}(")
    end = text.index("\n}\n", start) + 3
    return text[start:end]


@unittest.skipUnless(NODE, "node is needed to run the page's own code")
class SummaryRow(unittest.TestCase):
    """serve/web/dashboard.js: the Decode and Prefill figures, run with stand-ins for the page's helpers."""

    def kpis(self, live, totals, now=0.0):
        text = (WEB / "dashboard.js").read_text(encoding="utf-8")
        script = ("const out = {}; const html = (id, v) => { out[id] = v; }; const text = html;\n"
                  "const num = (v) => typeof v === 'number' && isFinite(v);\n"
                  "const fmt = (v, d = 0) => (num(v) ? v.toFixed(d) : '–'); const kfmt = (n) => (num(n) ? String(n) : '–');\n"
                  "const slotsOf = (l) => l.slots || [{slot: 0, state: l.state === 'idle' ? 'idle' : 'decoding'}];\n"
                  f"const totalHist = [{now}];\n"
                  f"const met = {{live: {json.dumps(live)}, totals: {json.dumps(totals)}, conversation_cache: {{}}}};\n"
                  f"{function_source(text, 'renderKpis')}\n"
                  "renderKpis(); console.log(JSON.stringify(out));")
        return run_node(script)

    TOTALS = {"requests": 12, "prompt_tokens": 90000, "reused": 5000, "output_tokens": 40000, "prompt_ms": 120000.0,
              "decode_ms": 1000000.0}

    def test_idle_shows_the_run_average_for_both(self):
        out = self.kpis({"state": "idle"}, self.TOTALS)
        self.assertIn("run average 40.0 t/s", out["k-decode-s"])
        self.assertTrue(out["k-prefill"].startswith("708"), "(90000 - 5000 reused) tokens in 120 s")
        self.assertIn("run average", out["k-prefill-s"])

    def test_live_values_stay_live(self):
        out = self.kpis({"state": "generating", "prefill_tok_s_mean": 600}, self.TOTALS, now=31.5)
        self.assertTrue(out["k-decode"].startswith("31.5"))
        self.assertTrue(out["k-prefill"].startswith("600"))
        self.assertEqual(out["k-prefill-s"], "this request")

    def test_without_totals_never_an_invented_zero(self):
        for totals in ({}, {"output_tokens": 0, "decode_ms": 0, "prompt_tokens": 0, "prompt_ms": 0}):
            out = self.kpis({"state": "idle"}, totals)
            self.assertEqual(out["k-decode-s"], "no requests yet", totals)
            self.assertTrue(out["k-prefill"].startswith("–"), totals)


class AddedCodeIsDisplayOnly(unittest.TestCase):
    """What the patch added reads numbers the page already has and writes them: no request, no eval, no address."""

    def test_nothing_but_arithmetic_and_text(self):
        piece = function_source((WEB / "dashboard.js").read_text(encoding="utf-8"), "renderKpis")
        forbidden = re.compile(r"\b(fetch|XMLHttpRequest|WebSocket|sendBeacon|eval|Function|import|require|"
                               r"insertAdjacentHTML|document\.write|subprocess|socket|urllib|requests|os\.system|"
                               r"open)\s*\(|https?://|\.src\s*=|new Image")
        self.assertIsNone(forbidden.search(piece), forbidden.search(piece) and forbidden.search(piece).group(0))


if __name__ == "__main__":
    unittest.main()
