# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/test_one_call_text.py - a reply held to one call (parallel_tool_calls: false, Anthropic's
disable_parallel_tool_use) ends with that call and no text after it: the next call's opening, already generated when
the first call closed, must not come back as the reply's text (it did: content "<tool_call>").  Plain HTTP on the mock
engine, so it runs without the SDKs.

    python -m unittest serve.test_one_call_text -v
"""
from __future__ import annotations

import json
import sys
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CALLS = ("</think>\n\n<tool_call>\n<function=a>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>\n"
         "<tool_call>\n<function=b>\n<parameter=x>\n2\n</parameter>\n</function>\n</tool_call>")
TEXT_THEN_CALLS = "</think>\n\nLet me check.\n" + CALLS[len("</think>\n\n"):]
TOOLS = [{"type": "function", "function": {"name": n, "parameters": {
    "type": "object", "properties": {"x": {"type": "string"}}}}} for n in ("a", "b")]


class OneCallText(unittest.TestCase):
    def base(self, script):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, script, max_context=8192), tok, ChatTemplate(ROOT / "serve/test_chat_template.jinja"))
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return f"http://127.0.0.1:{httpd.server_address[1]}"

    def post(self, url, body, stream=False):
        r = urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"}),
                                   timeout=60)
        if not stream:
            return json.load(r)
        return [json.loads(line[5:]) for line in (x.decode().strip() for x in r) if line.startswith("data:") and line != "data: [DONE]"]

    def chat(self, script, stream, **extra):
        body = {"model": "m", "messages": [{"role": "user", "content": "go"}], "tools": TOOLS, "max_tokens": 300,
                "stream": stream, **extra}
        out = self.post(self.base(script) + "/v1/chat/completions", body, stream)
        if not stream:
            m = out["choices"][0]["message"]
            return m.get("content") or "", [c["function"]["name"] for c in m.get("tool_calls") or []]
        text, names = "", {}
        for ch in out:
            for c in ch.get("choices") or []:
                d = c.get("delta") or {}
                text += d.get("content") or ""
                for tc in d.get("tool_calls") or []:
                    names[tc.get("index", 0)] = names.get(tc.get("index", 0), "") + ((tc.get("function") or {}).get("name") or "")
        return text, [names[k] for k in sorted(names)]

    def test_one_call_has_no_text_after_it(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.assertEqual(self.chat(CALLS, stream, parallel_tool_calls=False), ("", ["a"]))

    def test_text_before_the_call_stays(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                text, names = self.chat(TEXT_THEN_CALLS, stream, parallel_tool_calls=False)
                self.assertEqual(names, ["a"])
                self.assertEqual(text.strip(), "Let me check.")

    def test_both_calls_without_the_limit(self):
        self.assertEqual(self.chat(CALLS, False), ("", ["a", "b"]))

    def test_anthropic_disable_parallel_tool_use(self):
        tools = [{"name": n, "input_schema": {"type": "object", "properties": {"x": {"type": "string"}}}} for n in ("a", "b")]
        body = {"model": "m", "max_tokens": 300, "tools": tools, "messages": [{"role": "user", "content": "go"}],
                "tool_choice": {"type": "auto", "disable_parallel_tool_use": True}}
        # (thinking is off on this route unless the request asks for it: the script has no </think>)
        d = self.post(self.base(CALLS[len("</think>\n\n"):]) + "/v1/messages", body)
        self.assertEqual([b["name"] for b in d["content"] if b["type"] == "tool_use"], ["a"])
        self.assertEqual("".join(b.get("text", "") for b in d["content"] if b["type"] == "text").strip(), "")


if __name__ == "__main__":
    unittest.main()
