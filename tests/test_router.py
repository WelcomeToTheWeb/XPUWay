"""The router (xeway_router.py) against fake model servers: routing by the request's model, by the page's cookie,
the merged model list, streaming that passes as it comes, and the answers for an unknown name or no server."""
import http.client
import http.server
import json
import os
import sys
import threading
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import xeway_router as R          # noqa: E402


def fake_server(name, aliases=(), key=None):
    """A model server answering to `name` (and `aliases`): /v1/models, a chat that echoes who answered, a stream."""
    seen = []

    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _auth(self):
            if key and self.headers.get("Authorization") != f"Bearer {key}":
                self._send(401, {"error": "key"})
                return False
            return True

        def do_GET(self):
            seen.append(("GET", self.path, self.headers.get("Cookie")))
            if not self._auth():
                return
            if self.path == "/v1/models":
                return self._send(200, {"object": "list", "data": [{"id": n} for n in (name, *aliases)]})
            return self._send(200, {"server": name, "path": self.path})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            seen.append(("POST", self.path, body))
            if not self._auth():
                return
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for i in range(3):
                    data = f"data: {json.dumps({'server': name, 'i': i})}\n\n".encode()
                    self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                    self.wfile.flush()
                    time.sleep(0.15)
                self.wfile.write(b"0\r\n\r\n")
                return
            return self._send(200, {"server": name, "model": body.get("model")})

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, seen


class RouterTest(unittest.TestCase):
    def setUp(self):
        self.a, self.a_seen = fake_server("xeway-unsloth", aliases=("WebAI-Max",))
        self.b, self.b_seen = fake_server("xeway-atomic", key="k1")
        for srv in (self.a, self.b):
            self.addCleanup(srv.server_close)
            self.addCleanup(srv.shutdown)
        backs = [{"port": self.a.server_port, "id": "xeway-unsloth", "key": None,
                  "label": "WebAI-Max · Qwen3.8-Flash-Next (Unsloth UD) UD-IQ3_XXS"},
                 {"port": self.b.server_port, "id": "xeway-atomic", "key": "k1",
                  "label": "Qwen4-35B-A3B Uncensored (AtomicChat) AD-Q4_K_M"}]

        def names(port, key):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            c.request("GET", "/v1/models", headers={"Authorization": f"Bearer {key}"} if key else {})
            r = c.getresponse()
            body = json.loads(r.read())
            c.close()
            return [m["id"] for m in body["data"]] if r.status == 200 else None

        def fetch(port, auth):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            c.request("GET", "/v1/models", headers={"Authorization": auth} if auth else {})
            r = c.getresponse()
            body = json.loads(r.read())
            c.close()
            return body if r.status == 200 else None

        self.backs = backs
        self.table = R.Table(lambda: list(self.backs), names)
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), R.make_handler(self.table, fetch))
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)

    def req(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.srv.server_port, timeout=10)
        h = dict(headers or {})
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            h["Content-Type"] = "application/json"
        c.request(method, path, body=data, headers=h)
        r = c.getresponse()
        out = r.status, r.read()
        c.close()
        return out

    def test_by_model_name_alias_and_label(self):
        for model, server in (("xeway-unsloth", "xeway-unsloth"), ("WebAI-Max", "xeway-unsloth"),
                              ("webai-max", "xeway-unsloth"),
                              ("Qwen4-35B-A3B Uncensored (AtomicChat) AD-Q4_K_M", "xeway-atomic")):
            code, body = self.req("POST", "/v1/chat/completions", {"model": model, "messages": []},
                                  {"Authorization": "Bearer k1"})
            self.assertEqual(code, 200, model)
            self.assertEqual(json.loads(body)["server"], server, model)

    def test_chunked_body_reaches_the_server(self):
        # a client that streams its upload sends no Content-Length: the router read nothing and the server saw no
        # messages ("messages must be a non-empty list")
        c = http.client.HTTPConnection("127.0.0.1", self.srv.server_port, timeout=10)
        data = json.dumps({"model": "WebAI-Max", "messages": [{"role": "user", "content": "hi"}]}).encode()
        c.request("POST", "/v1/chat/completions", body=iter([data[:10], data[10:]]),
                  headers={"Content-Type": "application/json"}, encode_chunked=True)
        r = c.getresponse()
        self.assertEqual((r.status, json.loads(r.read())["server"]), (200, "xeway-unsloth"))
        self.assertEqual(self.a_seen[-1][2]["messages"], [{"role": "user", "content": "hi"}])
        c.request("POST", "/v1/chat/completions", body=json.dumps({"model": "WebAI-Max", "messages": []}),
                  headers={"Content-Type": "application/json"})                 # the same connection, next request
        r = c.getresponse()
        self.assertEqual(r.status, 200)
        r.read()
        c.close()

    def test_key_goes_to_the_server(self):
        code, _ = self.req("POST", "/v1/chat/completions", {"model": "xeway-atomic", "messages": []})
        self.assertEqual(code, 401)          # the router lends no key: the server's own check answers

    def test_unknown_model_goes_to_the_default(self):
        # a server on its own takes any model name; behind the router a client's old id must keep working
        code, body = self.req("POST", "/v1/chat/completions", {"model": "nope", "messages": []})
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["server"], "xeway-unsloth")          # the oldest
        code, body = self.req("POST", "/v1/chat/completions", {"model": "nope", "messages": []},
                              {"Cookie": "xeway_model=xeway-atomic", "Authorization": "Bearer k1"})
        self.assertEqual(json.loads(body)["server"], "xeway-atomic")           # or the page's choice

    def test_page_follows_the_cookie(self):
        _, body = self.req("GET", "/health")
        self.assertEqual(json.loads(body)["server"], "xeway-unsloth")          # the oldest by default
        _, body = self.req("GET", "/health", headers={"Cookie": "a=1; xeway_model=xeway-atomic",
                                                      "Authorization": "Bearer k1"})
        self.assertEqual(json.loads(body)["server"], "xeway-atomic")
        code, body = self.req("GET", "/api/router", headers={"Cookie": "xeway_model=xeway-atomic"})
        models = json.loads(body)["models"]
        self.assertEqual([m["id"] for m in models], ["xeway-unsloth", "xeway-atomic"])
        self.assertEqual([m["current"] for m in models], [False, True])

    def test_header_picks_the_model_over_the_cookie(self):
        # the Monitor reads every model's figures with X-XeWay-Model, whatever the page's picker says
        _, body = self.req("GET", "/metrics", headers={"Cookie": "xeway_model=xeway-unsloth",
                                                       "X-XeWay-Model": "xeway-atomic", "Authorization": "Bearer k1"})
        self.assertEqual(json.loads(body)["server"], "xeway-atomic")
        # a body's model still wins over the header
        _, body = self.req("POST", "/v1/chat/completions", {"model": "WebAI-Max", "messages": []},
                           {"X-XeWay-Model": "xeway-atomic"})
        self.assertEqual(json.loads(body)["server"], "xeway-unsloth")

    def test_models_merged_with_the_clients_key(self):
        _, body = self.req("GET", "/v1/models")
        self.assertEqual([m["id"] for m in json.loads(body)["data"]], ["xeway-unsloth", "WebAI-Max"])
        _, body = self.req("GET", "/v1/models", headers={"Authorization": "Bearer k1"})
        self.assertEqual([m["id"] for m in json.loads(body)["data"]], ["xeway-unsloth", "WebAI-Max", "xeway-atomic"])

    def test_stream_passes_as_it_comes(self):
        c = http.client.HTTPConnection("127.0.0.1", self.srv.server_port, timeout=10)
        c.request("POST", "/v1/chat/completions", body=json.dumps({"model": "WebAI-Max", "stream": True}),
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        self.assertEqual(r.getheader("Content-Type"), "text/event-stream")
        t0 = time.monotonic()
        first = r.read1(65536)
        t_first = time.monotonic() - t0
        rest = r.read()
        c.close()
        self.assertIn(b'"i": 0', first)
        self.assertLess(t_first, 0.25)                          # the first event before the last is written
        events = [ln for ln in (first + rest).split(b"\n") if ln.startswith(b"data:")]
        self.assertEqual(len(events), 3)

    def test_no_server(self):
        self.backs.clear()
        self.table._at = 0
        code, _ = self.req("GET", "/health")
        self.assertEqual(code, 503)


if __name__ == "__main__":
    unittest.main()
