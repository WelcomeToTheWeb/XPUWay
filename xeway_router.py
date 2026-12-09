"""One address for every running model: a small HTTP router in front of XeWay's model servers.

A request goes to the server whose model it names: the "model" field of its JSON body (OpenAI and Anthropic requests),
matched against each server's model names and aliases (its /v1/models) and the name XeWay shows for it (its label).
A request that names none (the web page's own traffic: its status, Monitor, About, pictures) goes to the model its
X-XeWay-Model header names (the Monitor reads every model's figures so), else to the one chosen in the page's picker
(the cookie xeway_model), else to the oldest running server.  A name no running server answers to goes there too, as
a server on its own takes any name (clients keep the model id they saw first).  GET /v1/models lists every running
model; GET /api/router lists them for the web page's picker.

The benchmark (xeway_bench.py) lives here too, as the router keeps running while a benchmark restarts the models:
GET /bench is its page, GET /api/bench/options and /api/bench/state what it shows, POST /api/bench/start|stop|remove
run it.  Starting restarts models, so a POST must come from this machine (or the network after `xeway bench lan on`)
and carry the header X-XeWay-Bench (a page of another site cannot send it without the router's leave).

It holds no key of its own: a request's Authorization goes to the server, which checks it as it does on its own port.
Standard library only: it runs with the system's python3, as xeway does."""
import http.client
import http.server
import json
import os
import sys
import threading
import time
import urllib.parse

COOKIE = "xeway_model"
HEADER = "X-XeWay-Model"
OLD_HEADER = "X-XPUWay-Model"   # the web pages of releases built before the rename (2026-12-07)
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "transfer-encoding",
       "upgrade", "host", "content-length"}
REFRESH_S = 3.0              # how often the list of servers and their model names is read again


def log(msg: str) -> None:
    """One line on the router's log (its stdout): what it refused, rerouted or could not reach."""
    sys.stdout.write(f"[router] {time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
    sys.stdout.flush()


class Table:
    """The running servers and the names each answers to; read again at most every REFRESH_S seconds.

    `servers()` gives [{"port", "label", "key", "id"}] for each running server, oldest first; `names(port, key)` gives
    the model names one answers to (its /v1/models ids), or None when it does not answer (yet)."""

    def __init__(self, servers, names):
        self._servers, self._names = servers, names
        self._lock = threading.Lock()
        self._at = 0.0
        self.backends: list[dict] = []

    def get(self) -> list[dict]:
        with self._lock:
            if time.monotonic() - self._at >= REFRESH_S:
                out = []
                for sv in self._servers():
                    ids = self._names(sv["port"], sv.get("key"))
                    out.append({**sv, "names": ids or [], "ready": ids is not None})
                self.backends, self._at = out, time.monotonic()
            return self.backends

    def find(self, name: str | None) -> dict | None:
        """The server a model name means: one of its names or its label, case and spacing aside."""
        if not name:
            return None
        want = " ".join(str(name).split()).lower()
        for b in self.get():
            if want in [n.lower() for n in b["names"]] or want == " ".join(str(b.get("label") or "").split()).lower() \
                    or want == str(b.get("id") or "").lower():
                return b
        return None


def model_of(body: bytes, ctype: str) -> str | None:
    """The "model" a JSON request body names (None for anything else)."""
    if not body or "json" not in (ctype or "").lower():
        return None
    try:
        v = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return None
    m = v.get("model") if isinstance(v, dict) else None
    return m if isinstance(m, str) and m.strip() else None


def cookie_model(header: str | None) -> str | None:
    for part in (header or "").split(";"):
        k, _, v = part.strip().partition("=")
        if k == COOKIE and v:
            return urllib.parse.unquote(v)
    return None


BENCH_PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "xeway_bench.html")
SETTINGS_PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "xeway_settings.html")
LOOPBACK = ("127.0.0.1", "::1", "::ffff:127.0.0.1")


def read_body(headers, rfile) -> bytes:
    """A request's body: Content-Length bytes, or a chunked body (Transfer-Encoding: chunked, no length: what clients
    that stream their upload send) read to its last chunk, so the server gets it whole and the connection is left at
    the next request."""
    if "chunked" in (headers.get("Transfer-Encoding") or "").lower():
        parts = []
        while True:
            line = rfile.readline(65537)
            if not line:
                raise ValueError("the chunked body ended early")
            size = int(line.split(b";", 1)[0].strip() or b"0", 16)
            if size == 0:
                while rfile.readline(65537) not in (b"\r\n", b"\n", b""):   # the trailer, up to its blank line
                    pass
                return b"".join(parts)
            parts.append(rfile.read(size))
            rfile.readline(3)                                                # the CRLF after the chunk
    n = int(headers.get("Content-Length") or 0)
    return rfile.read(n) if n > 0 else b""


def make_handler(table: Table, fetch_models, bench=None):
    """`fetch_models(port, auth)`: a server's /v1/models body (dict) with the client's Authorization, or None.
    `bench`: xeway_bench.Api (options, state, start, stop) with .lan() saying whether the network may start runs."""

    class Handler(http.server.BaseHTTPRequestHandler):
        server_version = "xeway-router"
        protocol_version = "HTTP/1.0"        # a body runs to the end of the connection: streams pass as they come

        def log_message(self, fmt, *args):   # one line per request on the router's log is noise; errors only
            pass

        def log_error(self, fmt, *args):
            log(f"{self.client_address[0]} {fmt % args}")

        def _json(self, code: int, obj) -> None:
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _names(self) -> list[dict]:
            return [{"id": (b["names"] or [b.get("label") or b["id"]])[0], "label": b.get("label") or "",
                     "port": b["port"], "ready": b["ready"]} for b in table.get()]

        def _pick(self, body: bytes) -> tuple[dict | None, str | None]:
            """The server for this request, and the name it asked for (None: the page's choice or the first)."""
            asked = model_of(body, self.headers.get("Content-Type", "")) or self.headers.get(HEADER) or self.headers.get(OLD_HEADER) or None
            if asked:
                b = table.find(asked)
                if b is not None:
                    return b, asked
            chosen = table.find(cookie_model(self.headers.get("Cookie")))
            backends = table.get()
            b = chosen or (backends[0] if backends else None)
            if asked and b is not None:
                log(f"{self.client_address[0]} {self.command} {self.path}: no running model is called {asked!r}; "
                    f"sent to {b.get('label') or b['id']} (port {b['port']})")
            return b, asked

        def _handle(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            try:
                body = read_body(self.headers, self.rfile)
            except ValueError as e:
                self.close_connection = True
                return self._json(400, {"error": {"type": "invalid_request_error",
                                                  "message": f"the request's body could not be read: {e}"}})
            if self.command == "GET" and path == "/api/router":
                chosen = table.find(cookie_model(self.headers.get("Cookie")))
                backends = table.get()
                cur = chosen or (backends[0] if backends else None)
                return self._json(200, {"models": [{**x, "current": cur is not None and x["port"] == cur["port"]}
                                                   for x in self._names()]})
            if self.command == "GET" and path in ("/v1/models", "/models"):
                return self._models()
            if bench is not None and (path in ("/bench", "/bench/") or path.startswith("/api/bench/")):
                return self._bench(path, body)
            if bench is not None and (path in ("/settings", "/settings/") or path.startswith("/api/settings")):
                return self._settings(path, body)
            b, asked = self._pick(body)
            if b is None:
                log(f"{self.client_address[0]} {self.command} {self.path}: 503, no model server is running")
                return self._json(503, {"error": {"type": "unavailable", "message": "no model server is running"}})
            self._forward(b["port"], body)

        def _bench(self, path: str, body: bytes) -> None:
            try:
                if self.command == "GET" and path in ("/bench", "/bench/"):
                    with open(BENCH_PAGE, "rb") as fh:
                        page = fh.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(page)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(page)
                    return
                if self.command == "GET" and path == "/api/bench/options":
                    return self._json(200, {**bench.options(), "may_start": self._may_start()[0],
                                            "why_not": self._may_start()[1]})
                if self.command == "GET" and path == "/api/bench/state":
                    return self._json(200, bench.state())
                if self.command == "POST" and path in ("/api/bench/start", "/api/bench/stop", "/api/bench/remove"):
                    ok, why = self._may_start()
                    if not ok:
                        return self._json(403, {"error": why})
                    if not self.headers.get("X-XeWay-Bench") or "json" not in (self.headers.get("Content-Type") or ""):
                        return self._json(400, {"error": "a benchmark request needs JSON and the X-XeWay-Bench header"})
                    req = json.loads(body or b"{}")
                    if not isinstance(req, dict):
                        return self._json(400, {"error": "a JSON object, please"})
                    if path.endswith("/start"):
                        log(f"{self.client_address[0]} starts a benchmark of {req.get('model')}")
                        return self._json(200, {"id": bench.start(req)})
                    if path.endswith("/stop"):
                        return self._json(200, {"stopping": bench.stop(req.get("id"))})
                    import xeway_bench
                    return self._json(200, {"removed": xeway_bench.remove(str(req.get("id") or ""))})
                return self._json(404, {"error": f"no {self.command} {path}"})
            except ValueError as e:
                return self._json(400, {"error": str(e)})
            except OSError as e:
                log(f"{self.client_address[0]} {self.command} {path}: {e}")
                return self._json(500, {"error": str(e)})

        def _settings(self, path: str, body: bytes) -> None:
            """The web page /settings and its API: GET /api/settings (each model's settings), POST
            /api/settings/apply {model, settings, restart} (JSON with the X-XeWay-Settings header, from this machine
            or with the network allowed, as a benchmark's start)."""
            try:
                if self.command == "GET" and path in ("/settings", "/settings/"):
                    with open(SETTINGS_PAGE, "rb") as fh:
                        page = fh.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(page)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(page)
                    return
                ok, why = self._may_start()
                if self.command == "GET" and path == "/api/settings":
                    return self._json(200, {**bench.settings(), "may_change": ok,
                                            "why_not": why.replace("a benchmark restarts models, so it is started",
                                                                   "settings restart models, so they are changed")})
                if self.command == "POST" and path == "/api/settings/apply":
                    if not ok:
                        return self._json(403, {"error": why})
                    if not self.headers.get("X-XeWay-Settings") or "json" not in (self.headers.get("Content-Type") or ""):
                        return self._json(400, {"error": "a settings change needs JSON and the X-XeWay-Settings header"})
                    req = json.loads(body or b"{}")
                    if not isinstance(req, dict):
                        return self._json(400, {"error": "a JSON object, please"})
                    log(f"{self.client_address[0]} changes the settings of {req.get('model')}: {req.get('settings')}")
                    return self._json(200, bench.apply(req, say=lambda m: log(f"settings: {m}")))
                if self.command == "POST" and path in ("/api/settings/update", "/api/settings/check-updates"):
                    if not ok:
                        return self._json(403, {"error": why})
                    ctype = self.headers.get("Content-Type") or ""
                    if not self.headers.get("X-XeWay-Settings") or "json" not in ctype:
                        return self._json(400, {"error": "an update needs JSON and the X-XeWay-Settings header"})
                    req = json.loads(body or b"{}")
                    if not isinstance(req, dict):
                        return self._json(400, {"error": "a JSON object, please"})
                    say = lambda m: log(f"updates: {m}")   # noqa: E731
                    if path.endswith("check-updates"):
                        log(f"{self.client_address[0]} checks the Hub for newer model files")
                        return self._json(200, bench.check_updates(say=say))
                    log(f"{self.client_address[0]} updates {req.get('model')} to the Hub's files")
                    return self._json(200, bench.update(req, say=say))
                return self._json(404, {"error": f"no {self.command} {path}"})
            except ValueError as e:
                return self._json(400, {"error": str(e)})
            except OSError as e:
                log(f"{self.client_address[0]} {self.command} {path}: {e}")
                return self._json(500, {"error": str(e)})

        def _may_start(self) -> tuple[bool, str]:
            if self.client_address[0] in LOOPBACK or (hasattr(bench, "lan") and bench.lan()):
                return True, ""
            return False, ("a benchmark restarts models, so it is started from the machine itself "
                           "(or allow the network there: xeway bench lan on)")

        def _models(self) -> None:
            data, seen = [], set()
            for b in table.get():
                got = fetch_models(b["port"], self.headers.get("Authorization"))
                for m in (got or {}).get("data") or []:
                    if isinstance(m, dict) and m.get("id") not in seen:
                        seen.add(m.get("id"))
                        data.append(m)
            self._json(200, {"object": "list", "data": data})

        def _forward(self, port: int, body: bytes) -> None:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=None)
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
            headers["Host"] = f"127.0.0.1:{port}"
            if body:
                headers["Content-Length"] = str(len(body))
            try:
                conn.request(self.command, self.path, body=body or None, headers=headers)
                r = conn.getresponse()
            except OSError as e:
                conn.close()
                log(f"{self.client_address[0]} {self.command} {self.path}: 502, port {port} did not answer: {e}")
                return self._json(502, {"error": {"type": "bad_gateway", "message": f"the model server on port {port} "
                                                  f"did not answer: {e}"}})
            try:
                self.send_response(r.status, r.reason)
                for k, v in r.getheaders():
                    if k.lower() not in HOP or (k.lower() == "content-length" and not r.chunked):
                        self.send_header(k, v)
                self.end_headers()
                while True:
                    chunk = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass                          # the client left: closing the server's side ends its request there too
            finally:
                conn.close()

        do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = _handle

    return Handler


def serve(host: str, port: int, table: Table, fetch_models, bench=None) -> None:
    srv = http.server.ThreadingHTTPServer((host, port), make_handler(table, fetch_models, bench))
    srv.daemon_threads = True
    srv.serve_forever()
