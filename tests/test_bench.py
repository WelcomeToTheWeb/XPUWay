"""The benchmark (xeway_bench.py): its prompts and settings, a whole run against a fake xeway and a fake streaming
model server (figures, the config put back byte for byte, what is restarted), stopping, the router's /api/bench and
the TUI's Bench section.  Nothing here touches a real server or ~/.local/state."""
import http.client
import http.server
import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import xeway_bench as B            # noqa: E402
import xeway_router as R           # noqa: E402


def fake_model_server(delay=0.0):
    """A streaming chat server: a few content chunks, then usage and the engine's timings in the last chunk."""
    seen = []

    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
            seen.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            n = min(body["max_tokens"], 20)
            for i in range(n):
                time.sleep(delay)
                d = {"choices": [{"delta": {"content": "x " if i < n - 1 else "ANSWER: 401"}, "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(d)}\n\n".encode())
                self.wfile.flush()
            last = {"choices": [{"delta": {}, "finish_reason": "length"}], "usage": {"completion_tokens": n,
                    "prompt_tokens": 30}, "timings": {"prompt_n": 30, "prompt_ms": 10.0, "predicted_n": n,
                                                     "predicted_ms": n * 5.0, "draft_n": 10, "draft_n_accepted": 6}}
            self.wfile.write(f"data: {json.dumps(last)}\n\ndata: [DONE]\n\n".encode())

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, seen


def fake_x(tmp: Path, port: int, running=True):
    """Just enough of xeway: one model config on disk, settings written into it, start/stop recorded."""
    X = types.SimpleNamespace(calls=[], __version__="9.9", HERE=tmp, CONCURRENCY=[1, 2, 4], CONTEXTS=[65536, 131072],
                              KV_TYPES=("int8", "fp16"), LAYOUT_WORDS={"one": "one card", "split": "layer split"})
    path = tmp / "m1.json"
    path.write_text(json.dumps({"parallel": 4, "args": ["--max-context", "131072"], "xeway": {"port": port}},
                               indent=2))
    X.orig = path.read_bytes()
    X.on = {"m1"} if running else set()

    def model():
        return {"id": "m1", "path": str(path), "cfg": json.loads(path.read_text())}
    X.models = lambda: [model()]
    X.servers = lambda: [{"id": i, "pid": 1} for i in sorted(X.on)]
    X.running = lambda mid: {"id": mid} if mid in X.on else None

    def apply_settings(m, p):
        if p.get("concurrency") == 99:
            raise ValueError("does not fit")
        cfg = json.loads(Path(m["path"]).read_text())
        cfg.update({"parallel": p.get("concurrency", cfg["parallel"]), "set": p})
        Path(m["path"]).write_text(json.dumps(cfg))
        X.calls.append(("apply", p))
    X.apply_settings = apply_settings

    def start(m, say=print, **kw):
        X.calls.append(("start", m["id"], m["cfg"].get("parallel")))
        X.on.add(m["id"])
        return True
    X.start = start

    def stop(only=None, say=print):
        X.calls.append(("stop", only and only["id"]))
        X.on.discard(only["id"])
        return True
    X.stop = stop
    X.serve_port = lambda cfg: port
    X.config_key = lambda cfg: None
    X.preset_of = lambda m: {"concurrency": m["cfg"]["parallel"]}
    X.release_of = lambda cfg: Path("/r/xeway-r99")
    X.xpus = lambda: ("sysfs", [{"name": "Arc Pro B70", "pci": "0000:03:00.0"}])
    X.model_label = lambda m, fb="": ("Test Model", "")
    X.fmt_ctx = lambda c: f"{c // 1024}K"
    X.layout_choices = lambda m: (["one"], "one card")
    X.layout_of = lambda cfg: {"layout": "one"}
    X.release_has = lambda cfg, f: False
    X.gpu_choices = lambda cfg, need, host: ([1], "")
    X.model_need = lambda m: None
    X.host_memory = lambda: {}
    X.layout_style = lambda cfg: "one"
    X.gpus_of = lambda cfg: 1
    X.par_of = lambda cfg: cfg.get("parallel", 1)
    X.ctx_of = lambda cfg: 131072
    X.arg_of = lambda cfg, f: None
    X.shared_on = lambda cfg: False
    X.ple_mode = lambda cfg: None
    X.PLE_MODES = ("disk", "ram")
    X.PLE_WORDS = {"disk": "read from disk", "ram": "held in RAM"}
    return X


class Pieces(unittest.TestCase):
    def test_requests_cover_the_count_and_carry_the_tag(self):
        rs = B.requests_for("decode", 8, "t1")
        self.assertEqual(len(rs), 8)
        self.assertEqual(len({r["text"] for r in rs}), 8)              # every request its own text: no cache reuse
        self.assertTrue(all(r["text"].startswith("[t1-") for r in rs))
        self.assertEqual(len(B.requests_for("reasoning", 1, "t")), 5)
        self.assertTrue(all(r["want"] is not None and r["think"] for r in B.requests_for("reasoning", 1, "t")))
        self.assertGreater(len(B.requests_for("prompt", 1, "t")[0]["text"]), 12000)   # ~4K tokens
        with self.assertRaises(ValueError):
            B.requests_for("nope", 1, "t")

    def test_parse_value(self):
        self.assertIs(B.parse_value("shared", "off"), False)
        self.assertEqual(B.parse_value("context", "128k"), 131072)
        self.assertEqual(B.parse_value("concurrency", "4"), 4)
        self.assertEqual(B.parse_value("extra_args", " --prefill 4096 "), "--prefill 4096")
        for k, v in (("shared", "maybe"), ("context", "lots"), ("gpus", "two"), ("color", "red")):
            with self.assertRaises(ValueError):
                B.parse_value(k, v)

    def test_table_rows_average_rounds_and_show_the_change(self):
        j = {"results": [
            {"name": "as it is", "levels": [{"at_once": 1, "tok_s": 100.0}, {"at_once": 1, "tok_s": 110.0},
                                            {"at_once": 2, "tok_s": 180.0, "right": "4/5"}]},
            {"name": "KV fp16", "levels": [{"at_once": 1, "tok_s": 115.5}, {"at_once": 2, "tok_s": 171.0}]},
            {"name": "too big", "error": "the settings were refused: does not fit", "levels": []}]}
        rows = B.table_rows(j)
        self.assertEqual(rows[0]["tok_s"], 105.0)
        self.assertEqual(rows[1]["right"], "4/5")
        self.assertEqual(rows[2]["delta"], 10.0)
        self.assertEqual(rows[3]["delta"], -5.0)
        self.assertIn("does not fit", rows[4]["error"])
        text = "\n".join(B.report({"id": "x", "status": "done", "spec": {"test": "decode", "at_once": [1, 2]},
                                   **j}))
        self.assertIn("+10.0%", text)


class WholeRun(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.old_dir, B.DIR = B.DIR, self.tmp / "bench"
        self.srv, self.seen = fake_model_server()
        self.X = fake_x(self.tmp, self.srv.server_address[1])

    def tearDown(self):
        B.DIR = self.old_dir
        self.srv.shutdown()

    def run_spec(self, spec):
        spec, _m = B.check_spec(self.X, spec)
        d = B.DIR / "job1"
        d.mkdir(parents=True)
        B._write(d / "spec.json", spec)
        B._write(d / "job.json", {"id": "job1", "status": "starting", "spec": spec, "results": []})
        r = B.Runner(self.X, d)
        return r, d

    def test_compare_restarts_puts_back_and_measures(self):
        r, d = self.run_spec({"model": "m1", "test": "decode", "at_once": [1, 2],
                              "variants": [{"settings": {}}, {"settings": {"concurrency": 2}},
                                           {"settings": {"concurrency": 99}}]})
        r.run()
        j = B.job("job1")
        self.assertEqual(j["status"], "done")
        self.assertEqual(Path(self.X.models()[0]["path"]).read_bytes(), self.X.orig)     # byte for byte
        res = j["results"]
        self.assertEqual([len(x["levels"]) for x in res], [2, 2, 0])
        self.assertIn("does not fit", res[2]["error"])
        lv = res[0]["levels"][0]
        self.assertEqual(lv["requests"], 4)
        self.assertEqual(lv["engine_decode"], 200.0)       # 20 tokens in 100 ms
        self.assertEqual(lv["drafts"], 60)
        self.assertGreater(lv["tok_s"], 0)
        # as it is: no restart; the change: written and started; at the end: started again with its own settings
        starts = [c for c in self.X.calls if c[0] == "start"]
        self.assertEqual(starts[0][2], 2)
        self.assertEqual(starts[-1][2], 4)
        self.assertTrue(all(b.get("chat_template_kwargs") == {"enable_thinking": False} for b in self.seen))
        self.assertTrue(all(b["stream"] and b["temperature"] == 0 for b in self.seen))
        self.assertEqual(len((d / "requests.jsonl").read_text().splitlines()), 16)
        self.assertEqual(json.loads((d / "env.json").read_text())["cards"][0]["name"], "Arc Pro B70")

    def test_a_model_that_was_stopped_is_stopped_again(self):
        self.X.on.clear()
        r, _d = self.run_spec({"model": "m1", "test": "decode", "at_once": [1]})
        r.run()
        self.assertEqual(B.job("job1")["status"], "done")
        self.assertIn(("stop", "m1"), self.X.calls)
        self.assertEqual(self.X.on, set())

    def test_stop_ends_early_and_puts_back(self):
        self.srv.shutdown()
        self.srv, self.seen = fake_model_server(delay=0.05)
        self.X.serve_port = lambda cfg: self.srv.server_address[1]
        r, _d = self.run_spec({"model": "m1", "test": "reasoning", "at_once": [1, 2],
                               "variants": [{"settings": {}}, {"settings": {"concurrency": 2}}]})
        t = threading.Thread(target=r.run)
        t.start()
        time.sleep(0.6)
        r.on_term()
        t.join(10)
        self.assertFalse(t.is_alive())
        j = B.job("job1")
        self.assertEqual(j["status"], "stopped")
        self.assertEqual(Path(self.X.models()[0]["path"]).read_bytes(), self.X.orig)
        self.assertEqual(len(j["results"]), 1)                    # the second setting never ran

    def test_check_spec_refuses_bad_input(self):
        for bad in ({"model": "nope"}, {"model": "m1", "test": "x"}, {"model": "m1", "at_once": [0]},
                    {"model": "m1", "repeat": 9}, {"model": "m1", "variants": [{"settings": {"color": 1}}]}):
            with self.assertRaises(ValueError):
                B.check_spec(self.X, dict(bad))

    def test_compare_variants(self):
        m = self.X.models()[0]
        vs = B.compare_variants(self.X, m, "concurrency", [1, 4, 2])
        self.assertEqual([v["settings"] for v in vs], [{}, {"concurrency": 1}, {"concurrency": 2}])
        with self.assertRaises(ValueError):
            B.compare_variants(self.X, m, "concurrency", [4])          # only the current value
        with self.assertRaises(ValueError):
            B.compare_variants(self.X, m, "shared", [True])            # this release has no shared pass

    def test_dead_run_reads_as_failed(self):
        d = B.DIR / "job2"
        d.mkdir(parents=True)
        B._write(d / "job.json", {"id": "job2", "status": "running", "pid": 2 ** 22 + 12345})
        self.assertEqual(B.job("job2")["status"], "failed")
        self.assertIsNone(B.active())
        self.assertIsNone(B.job("../etc"))


class RouterApi(unittest.TestCase):
    def setUp(self):
        self.started = []

        class FakeBench:
            def options(s):
                return {"tests": [], "at_once": [[1]], "models": []}

            def state(s):
                return {"active": None, "jobs": []}

            def start(s, spec):
                if spec.get("model") == "bad":
                    raise ValueError("no installed model 'bad'")
                self.started.append(spec)
                return "job9"

            def stop(s, jid):
                return False

            def lan(s):
                return False
        table = R.Table(lambda: [], lambda p, k: None)
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), R.make_handler(table, lambda p, a: None,
                                                                                   FakeBench()))
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def tearDown(self):
        self.srv.shutdown()

    def req(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.srv.server_address[1], timeout=5)
        c.request(method, path, body=json.dumps(body).encode() if body is not None else None, headers=headers or {})
        r = c.getresponse()
        data = r.read()
        return r.status, data

    def test_page_and_reads(self):
        st, page = self.req("GET", "/bench")
        self.assertEqual(st, 200)
        self.assertIn(b"XeWay", page)
        st, data = self.req("GET", "/api/bench/options")
        self.assertEqual(st, 200)
        self.assertTrue(json.loads(data)["may_start"])            # from this machine
        self.assertEqual(self.req("GET", "/api/bench/state")[0], 200)

    def test_start_needs_json_and_the_header(self):
        st, _ = self.req("POST", "/api/bench/start", {"model": "m"}, {"Content-Type": "text/plain"})
        self.assertEqual(st, 400)
        self.assertEqual(self.started, [])
        hdr = {"Content-Type": "application/json", "X-XeWay-Bench": "1"}
        st, data = self.req("POST", "/api/bench/start", {"model": "m"}, hdr)
        self.assertEqual((st, json.loads(data)), (200, {"id": "job9"}))
        st, data = self.req("POST", "/api/bench/start", {"model": "bad"}, hdr)
        self.assertEqual(st, 400)
        self.assertIn("bad", json.loads(data)["error"])

    def test_without_bench_the_paths_go_to_the_servers(self):
        table = R.Table(lambda: [], lambda p, k: None)
        h = R.make_handler(table, lambda p, a: None)
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=5)
        c.request("GET", "/bench")
        self.assertEqual(c.getresponse().status, 503)               # no model server: the usual answer
        srv.shutdown()


class TuiSection(unittest.TestCase):
    def test_bench_section_draws_and_starts(self):
        from tests.test_tui import fake_backend
        from xeway_tui import app as A, views as V
        from xeway_tui.canvas import Canvas
        from xeway_tui.theme import Glyphs
        tmp = Path(tempfile.mkdtemp())
        old, B.DIR = B.DIR, tmp / "bench"
        try:
            X = fake_backend(True, True)
            X.HERE = Path(__file__).resolve().parents[1]
            app = A.App(X, Glyphs(True))
            app.live.poll()
            app.tick()
            spawned = []
            orig_start = B.start
            B.start = lambda X_, spec: spawned.append(spec) or "job-x"
            try:
                app.key("6")
                for w, h in ((80, 24), (120, 36)):
                    cv = Canvas(size=(h, w), glyphs=app.g)
                    V.draw(app, cv)
                    out = cv.text()
                    self.assertIn("BENCHMARK", out)
                    self.assertIn("Decode speed", out)
                    self.assertIn("? help", out)
                app.key("DOWN")
                app.key("RIGHT")                                   # test: long prompts
                for _ in range(5):
                    app.key("DOWN")
                self.assertEqual(app.bench["row"], app.BENCH_START)      # Values skipped: nothing compared
                app.key("ENTER")
                self.assertEqual(app.overlay["kind"], "confirm")
                app.key("RIGHT")
                app.key("ENTER")
                self.assertEqual(spawned[0]["test"], "prompt")
                self.assertEqual(spawned[0]["at_once"], [1, 2, 4])
            finally:
                B.start = orig_start
        finally:
            B.DIR = old


if __name__ == "__main__":
    unittest.main()
