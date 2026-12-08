#!/usr/bin/env python3
"""The README's TUI screenshots: the real TUI on this machine's servers, drawn on a Canvas and rendered to PNG in the
TUI's own 256-colour theme.  Nothing it presses changes anything (the setup stops at step 5).  Two chats go to the
router (:32123, model WebAI-Max, or XEWAY_SHOT_MODEL) so the Running screen shows a model at work.

    python3 tools/screenshots/tui_shot.py [OUTDIR]      (default docs/screenshots)"""
import importlib.machinery, importlib.util, os, sys, time
from pathlib import Path
X_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(X_DIR))
loader = importlib.machinery.SourceFileLoader("xeway", str(X_DIR / "xeway"))
spec = importlib.util.spec_from_loader("xeway", loader)
X = importlib.util.module_from_spec(spec); sys.modules["xeway"] = X; loader.exec_module(X)
from xeway_tui import app as A, views as V
from xeway_tui.canvas import Canvas
from xeway_tui.theme import Glyphs
from PIL import Image, ImageDraw, ImageFont

W, H = 132, 38
BG, FG = (24, 26, 33), (214, 216, 222)
COL = {"accent": (0, 135, 255), "head": (0, 135, 255), "key": (0, 135, 255), "sel_dim": (0, 135, 255),
       "mute": (138, 138, 138), "ok": (0, 215, 135), "warn": (255, 175, 0), "bad": (255, 95, 95),
       "bar_bg": (68, 68, 68), "sel": (255, 255, 255), "brand": (95, 95, 255)}
BOLD = {"accent", "head", "key", "sel", "sel_dim", "bad", "brand"}
F = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"; FB = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
SIZE = 16
font, fontb = ImageFont.truetype(F, SIZE), ImageFont.truetype(FB, SIZE)
CW = round(font.getlength("M")); CH = round(SIZE * 1.32)


FALLBACK = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", SIZE)
_NOTDEF = bytes(font.getmask("\U0010FFFD"))


def glyph_font(ch, bold):
    if ch.isascii() or bytes(font.getmask(ch)) != _NOTDEF:
        return fontb if bold else font
    return FALLBACK


def redact(cv: Canvas):
    """The home folder as ~ (paths in the server lines)."""
    home = str(Path.home())
    for y in range(cv.h):
        row = "".join(cv.grid[y])
        i = row.find(home)
        while i >= 0:
            n = len(home) - 1
            cv.grid[y][i] = "~"
            del cv.grid[y][i + 1:i + 1 + n]; cv.grid[y] += [" "] * n
            del cv.styles[y][i + 1:i + 1 + n]; cv.styles[y] += [""] * n
            row = "".join(cv.grid[y]); i = row.find(home)


def render(cv: Canvas, path: Path):
    redact(cv)
    pad = 16
    img = Image.new("RGB", (cv.w * CW + 2 * pad, cv.h * CH + 2 * pad + 28), BG)
    d = ImageDraw.Draw(img)
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):   # a window frame's three dots
        d.ellipse((pad + i * 20, 10, pad + i * 20 + 12, 22), fill=c)
    top = pad + 20
    for y in range(cv.h):
        for x in range(cv.w):
            st = cv.styles[y][x] or "text"
            ch = cv.grid[y][x]
            x0, y0 = pad + x * CW, top + y * CH
            if st == "sel":
                d.rectangle((x0, y0, x0 + CW, y0 + CH), fill=(0, 135, 255))
            if ch != " ":
                d.text((x0, y0 + 2), ch, font=glyph_font(ch, st in BOLD), fill=COL.get(st, FG))
    img.save(path)


def snap(app, out, name, h=H):
    cv = Canvas(size=(h, W), glyphs=app.g)
    V.draw(app, cv)
    render(cv, out / f"tui-{name}.png")
    print("wrote", out / f"tui-{name}.png", flush=True)


def busy(n_chats=2, tokens=3000):
    """Chats through the router while the Running screen is taken, so it shows a model at work."""
    import json, threading, urllib.request
    def one(i):
        body = {"model": os.environ.get("XEWAY_SHOT_MODEL", "WebAI-Max"), "max_tokens": tokens, "temperature": 0.7,
                "messages": [{"role": "user", "content": ["Write a long, detailed guide to brewing coffee at home.",
                                                         "Explain in depth how GPUs run neural networks."][i % 2]}]}
        try:
            urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:32123/v1/chat/completions",
                json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=300).read()
        except Exception as e:
            print("chat:", e)
    ts = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(n_chats)]
    for t in ts:
        t.start()
    return ts


def settle(app, sec):
    t = time.time()
    while time.time() - t < sec:
        app.live.poll(); app.tick(); time.sleep(0.5)


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    app = A.App(X, Glyphs(True))
    settle(app, 2)
    ts = busy()
    settle(app, 9)                          # the history graphs fill with the chats' load
    app.key("1"); app.tick(); snap(app, out, "running", 31)
    for t in ts:
        t.join()
    app.key("3"); app.tick()
    for _ in range(5):
        app.key("DOWN"); app.tick()         # Qwen4-35B-A3B
    app.key("RIGHT"); app.tick(); settle(app, 1)
    app.key("RIGHT"); settle(app, 25)       # its quants: sizes from Hugging Face, fit badges
    for _ in range(14):
        app.key("DOWN"); app.tick()         # UD-Q4_K_XL
    snap(app, out, "models", 35)
    app.key("ESC"); app.tick()
    app.key("n"); settle(app, 3)            # setup: family, model, quant, then cards and parameters
    for _ in range(5):
        app.key("DOWN"); app.tick()
    app.key("ENTER"); settle(app, 3)
    app.key("ENTER"); settle(app, 15)
    for _ in range(14):
        app.key("DOWN"); app.tick()
    app.key("ENTER"); settle(app, 4); snap(app, out, "setup-cards", 24)
    app.key("ENTER"); settle(app, 4); snap(app, out, "setup-fit", 24)
    for _ in range(4):
        app.key("ESC"); app.tick()


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else X_DIR / "docs/screenshots")
