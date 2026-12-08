"""Colours and glyphs: graphite (the terminal's own background and text) with one electric-blue accent.

Green, amber and red only ever mean a status, and they always come with a symbol (✓ ~ ✗ !), so nothing depends on
colour alone.  NO_COLOR, TERM=dumb or a monochrome terminal fall back to bold / dim / reverse; a terminal that is not
UTF-8 gets ASCII glyphs."""
import locale
import os

STYLES = ("text", "mute", "accent", "head", "ok", "warn", "bad", "sel", "sel_dim", "key", "bar_bg", "brand")


def color_wanted(env=os.environ) -> bool:
    return not env.get("NO_COLOR") and env.get("TERM", "") not in ("dumb", "") and not env.get("XEWAY_NO_COLOR")


def utf8_wanted(env=os.environ) -> bool:
    if env.get("XEWAY_ASCII") or env.get("TERM") == "dumb":
        return False
    enc = (locale.getpreferredencoding(False) or "").lower()
    return "utf" in enc or "utf" in (env.get("LANG", "") + env.get("LC_ALL", "")).lower()


class Glyphs:
    def __init__(self, utf8: bool = True):
        u = utf8
        self.ok = "✓" if u else "+"
        self.no = "✗" if u else "x"
        self.part = "~"
        self.warn = "!"
        self.on = "●" if u else "*"
        self.off = "○" if u else "o"
        self.cur = "▸" if u else ">"
        self.dot = "·" if u else "-"
        self.vbar = "│" if u else "|"
        self.hbar = "─" if u else "-"
        self.more = "…" if u else "~"
        self.right = "›" if u else ">"
        self.left = "‹" if u else "<"
        self.dash = "–" if u else "-"
        self.full = "█" if u else "#"
        self.empty = "░" if u else "."
        self.spark = "▁▂▃▄▅▆▇█" if u else " .:-=+*#"
        self.spin = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏" if u else "|/-\\"
        self.deg = "°" if u else ""
        self.ud = "↑↓" if u else "Up/Dn"
        self.lr = "←→" if u else "Lt/Rt"
        self.caret = "▏" if u else "_"
        self.tl, self.tr, self.bl, self.br = ("╭", "╮", "╰", "╯") if u else ("+", "+", "+", "+")
        # the logo's chip (docs/images/xeway-logo.png): one glyph in the top bar, three rows in the help; none in ASCII
        self.chip = "▣ " if u else ""
        self.logo = (" ╻╻╻ ", "╺┫▣┣╸", " ╹╹╹ ") if u else ()


def curses_attrs(curses, color: bool) -> dict:
    """Style name -> curses attribute.  Called after initscr()."""
    A = {k: 0 for k in STYLES}
    A.update(mute=curses.A_DIM, accent=curses.A_BOLD, brand=curses.A_BOLD, head=curses.A_BOLD, ok=curses.A_BOLD,
             warn=curses.A_BOLD, bad=curses.A_BOLD, sel=curses.A_REVERSE, sel_dim=curses.A_BOLD, key=curses.A_BOLD,
             bar_bg=curses.A_DIM)
    if not curses.has_colors():
        return A
    try:                     # the terminal's own colours for everything not styled (curses would paint white on black)
        curses.start_color()
        curses.use_default_colors()
    except curses.error:
        return A
    if not color:
        return A
    rich = curses.COLORS >= 256
    blue = 33 if rich else curses.COLOR_BLUE           # electric blue (#0087ff)
    grey = 245 if rich else -1
    green = 42 if rich else curses.COLOR_GREEN
    amber = 214 if rich else curses.COLOR_YELLOW
    red = 203 if rich else curses.COLOR_RED
    white = 231 if rich else curses.COLOR_WHITE
    track = 238 if rich else -1
    indigo = 63 if rich else curses.COLOR_BLUE         # the logo's chip (#5f5fff)
    pairs = {"brand": (indigo, -1), "accent": (blue, -1), "mute": (grey, -1), "ok": (green, -1), "warn": (amber, -1),
             "bad": (red, -1), "sel": (white, blue), "key": (blue, -1), "bar_bg": (track, -1)}
    for i, (name, (fg, bg)) in enumerate(pairs.items(), start=1):
        try:
            curses.init_pair(i, fg, bg)
        except curses.error:
            continue
        p = curses.color_pair(i)
        A[name] = p | {"accent": curses.A_BOLD, "sel": curses.A_BOLD, "key": curses.A_BOLD,
                       "brand": curses.A_BOLD}.get(name, 0)
        if name == "mute" and not rich:
            A[name] = curses.A_DIM
    A["head"] = A["accent"]
    A["sel_dim"] = A["accent"]
    return A
