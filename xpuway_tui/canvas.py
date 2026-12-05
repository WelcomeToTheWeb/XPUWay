"""Drawing: a Canvas writes styled text into a curses window, or into a plain grid for the tests.  Nothing here knows
about XPUWay; views draw through these few calls only."""


def clip(s: str, w: int, more: str = "…") -> str:
    s = str(s).replace("\n", " ").replace("\t", " ")
    if w <= 0:
        return ""
    return s if len(s) <= w else (s[:w - 1] + more if w > 1 else s[:w])


def fmt_bytes(b, unit="GiB") -> str:
    if not isinstance(b, (int, float)):
        return "?"
    return f"{b / 2 ** 30:.1f} GiB" if unit == "GiB" else f"{b / 1e9:.1f} GB"


def fmt_dur(s) -> str:
    if not isinstance(s, (int, float)) or s < 0:
        return "?"
    s = int(s)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m"
    if s < 86400:
        return f"{s // 3600}h{s % 3600 // 60:02d}m"
    return f"{s // 86400}d{s % 86400 // 3600}h"


def wrap(text: str, w: int) -> list[str]:
    out = []
    for para in str(text).split("\n"):
        line = ""
        for word in para.split(" "):
            if len(line) + len(word) + (1 if line else 0) > w:
                if line:
                    out.append(line)
                while len(word) > w:
                    out.append(word[:w])
                    word = word[w:]
                line = word
            else:
                line = f"{line} {word}" if line else word
        out.append(line)
    return out


class Canvas:
    """A window to draw in.  `attrs` maps a style name to a curses attribute (empty in the tests)."""

    def __init__(self, win=None, attrs=None, glyphs=None, size=None):
        self.win, self.A, self.g = win, attrs or {}, glyphs
        self.h, self.w = size if size else win.getmaxyx()
        self.grid = None if win else [[" "] * self.w for _ in range(self.h)]
        self.styles = None if win else [[""] * self.w for _ in range(self.h)]
        self.cursor = None

    def put(self, y: int, x: int, s: str, style: str = "text", w: int | None = None) -> int:
        """Write `s` at y, x, clipped to `w` columns (default: to the right edge).  Returns the x after it."""
        if y < 0 or y >= self.h or x >= self.w or x < 0:
            return x
        room = self.w - x if w is None else min(w, self.w - x)
        s = clip(s, room, self.g.more if self.g else "…")
        if y == self.h - 1 and x + len(s) >= self.w:
            s = s[:max(0, self.w - x - 1)]             # curses cannot write the bottom-right cell
        if not s:
            return x
        if self.win is not None:
            try:
                self.win.addstr(y, x, s, self.A.get(style, 0))
            except Exception:                           # a resize between measuring and drawing
                pass
        else:
            for i, ch in enumerate(s):
                self.grid[y][x + i] = ch
                self.styles[y][x + i] = style
        return x + len(s)

    def segs(self, y: int, x: int, parts, w: int | None = None) -> int:
        """Write [(text, style), ...] one after another within `w` columns."""
        end = self.w if w is None else min(self.w, x + w)
        for text, style in parts:
            if x >= end:
                break
            x = self.put(y, x, text, style, end - x)
        return x

    def fill(self, y: int, x: int, w: int, style: str = "text", ch: str = " ") -> None:
        self.put(y, x, ch * max(0, w), style, w)

    def hline(self, y: int, x: int, w: int, style: str = "mute") -> None:
        self.put(y, x, (self.g.hbar if self.g else "-") * max(0, w), style, w)

    def vline(self, y: int, x: int, h: int, style: str = "mute") -> None:
        for i in range(h):
            self.put(y + i, x, self.g.vbar if self.g else "|", style, 1)

    def box(self, y: int, x: int, h: int, w: int, style: str = "accent", title: str = "") -> None:
        g = self.g
        self.put(y, x, g.tl + g.hbar * (w - 2) + g.tr, style)
        for i in range(1, h - 1):
            self.put(y + i, x, g.vbar, style, 1)
            self.fill(y + i, x + 1, w - 2)
            self.put(y + i, x + w - 1, g.vbar, style, 1)
        self.put(y + h - 1, x, g.bl + g.hbar * (w - 2) + g.br, style)
        if title:
            self.put(y, x + 2, f" {title} ", "head", w - 4)

    def text(self) -> str:
        """The test grid as text (one line a row, right spaces kept off)."""
        return "\n".join("".join(r).rstrip() for r in self.grid)

    def style_at(self, y: int, x: int) -> str:
        return self.styles[y][x]


def bar(frac, w: int, g) -> tuple[str, str]:
    """A bar of `w` cells for 0..1: the filled part and the rest."""
    frac = 0.0 if not isinstance(frac, (int, float)) else max(0.0, min(1.0, frac))
    n = int(round(frac * w))
    return g.full * n, g.empty * (w - n)


def spark(values, w: int, g, top: float | None = None) -> str:
    vals = [v for v in list(values)[-w:]]
    if not vals:
        return ""
    hi = top if top else max([v for v in vals if isinstance(v, (int, float))] or [1]) or 1
    out = ""
    for v in vals:
        if not isinstance(v, (int, float)):
            out += " "
            continue
        i = int(max(0.0, min(1.0, v / hi)) * (len(g.spark) - 1) + 0.5)
        out += g.spark[i]
    return out
