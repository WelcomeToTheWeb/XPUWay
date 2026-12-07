# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/xpu_stats.py - every Intel card's figures for the web Dashboard (GET /api/xpu).

The server's own /metrics `hardware` covers the card(s) the engine opened through its own probe; a layer split over
two cards (--layer-split N --split-device PCI) shows only the first.  This module reads every card:

* XPU Manager's exporter (xpumd, Prometheus text at XESTRATA_XPUMD, default http://127.0.0.1:9471/metrics - the
  gpu-ai-skills full-system-monitoring stack): engine-class utilisation, VRAM, memory bandwidth, PCIe traffic, clocks,
  power, temperatures, throttle state.
* else sysfs (hwmon power/temps, GT clocks, PCIe link) and the xe driver's fdinfo cycles for the load.

A sampler thread keeps two minutes of history per card while a page polls, and stops after a minute without one.
Standard library only.
"""
from __future__ import annotations

import glob
import json
import os
import re
import threading
import time
import urllib.request

try:
    from serve import envvars
except ImportError:            # run as a script from serve/
    import envvars  # type: ignore[no-redef]

XPUMD_URL = envvars.get("XPUMD") or "http://127.0.0.1:9471/metrics"
HISTORY = 120            # samples kept per series (one a second)
IDLE_STOP_S = 60         # the sampler stops this long after the last request
POWER_SANE_W = 5000      # above any one card's draw: a reading past it is a counter wrap, not power
SERIES = ("busy", "compute", "copy", "mem_bw", "power", "temp", "pcie_rx", "pcie_tx", "freq", "mem_used")
NAMES = {"e223": "Arc Pro B70", "e221": "Arc Pro B60", "e20b": "Arc B580", "e20c": "Arc B570"}

_lab = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')


def _prom(text: str):
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        head, _, val = line.rpartition(" ")
        name, _, rest = head.partition("{")
        try:
            v = float(val)
        except ValueError:
            continue
        yield name, dict(_lab.findall(rest)), v


def _rd(path: str, conv=int):
    try:
        with open(path) as f:
            return conv(f.read().strip())
    except (OSError, ValueError, TypeError):
        return None


def _model_name(raw: str) -> str:
    return raw.replace("Intel(R) Arc(TM) ", "Arc ").replace(" Graphics", "").strip()


def from_xpumd(url: str = XPUMD_URL) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=1.5) as r:
            text = r.read().decode(errors="replace")
    except (OSError, ValueError):
        return None
    cards: dict = {}
    for name, lb, v in _prom(text):
        pci = lb.get("pci_bdf")
        if not pci:
            continue
        c = cards.setdefault(pci, {"pci": pci})
        if name == "hw_gpu_info":
            c["name"] = _model_name(lb.get("hw_model", ""))
            c["device_id"] = lb.get("pci_device_id")
            # the card's own capability (its switch), not the link the board gave it: link_info() reads that
            c["link_max_gen"] = int(lb["pci_link_gen"]) if lb.get("pci_link_gen", "").isdigit() else None
            c["link_max_width"] = int(lb["pci_lanes"]) if lb.get("pci_lanes", "").isdigit() else None
        elif name == "hw_gpu_utilization_ratio":
            task = lb.get("hw_gpu_task", "")
            key = {"all": "busy", "compute-all": "compute", "copy-all": "copy", "media-all": "media",
                   "render-all": "render"}.get(task)
            if key:
                c[key] = round(v * 100, 1)
        elif name == "hw_memory_usage_bytes":
            c["mem_used"] = v
        elif name == "hw_memory_size_bytes":
            c["mem_total"] = v
            c["mem_type"] = lb.get("hw_memory_type")
        elif name == "hw_memory_bandwidth_utilization_ratio":
            c["mem_bw"] = round(v * 100, 2)
        elif name == "hw_memory_bandwidth_limit_bytes_per_second":
            c["mem_bw_max"] = v
        elif name == "hw_memory_io_rate_bytes_per_second":
            c["mem_io"] = v
        elif name == "hw_gpu_io_rate_bytes_per_second":
            c["pcie_io"] = v
        elif name == "hw_gpu_bandwidth_utilization_ratio":
            c["pcie_util"] = round(v * 100, 3)
        elif name == "hw_gpu_bandwidth_limit_bytes_per_second":
            c["pcie_max"] = v
        elif name == "hw_gpu_io_bytes_total":
            c["_rx" if lb.get("network_io_direction") == "receive" else "_tx"] = v
        elif name == "hw_power_watts":
            if not 0 <= v < POWER_SANE_W:   # xpumd's rate over an energy counter that wrapped: one absurd sample
                continue
            loc = lb.get("hw_sensor_location")
            if loc == "card":
                c["power"] = round(v, 1)
            elif loc == "package":
                c["power_pkg"] = round(v, 1)
        elif name == "hw_energy_joules_total" and lb.get("hw_sensor_location") == "card":
            c["energy_j"] = v
        elif name == "hw_temperature_celsius":
            loc = lb.get("hw_sensor_location")
            key = {"gpu": "temp", "memory": "mem_temp", "voltage_regulator": "vr_temp", "global": "hot_temp"}.get(loc)
            if key:
                c[key] = v
        elif name == "hw_frequency_hertz" and lb.get("aggregation") == "avg":
            dom = lb.get("hw_frequency_domain")
            if dom == "gpu":
                c["freq"] = round(v / 1e6)
            elif dom == "media":
                c["freq_media"] = round(v / 1e6)
        elif name == "hw_frequency_limit_hertz" and lb.get("hw_frequency_domain") == "gpu":
            c["freq_max" if lb.get("hw_limit_type") == "max" else "freq_min"] = round(v / 1e6)
        elif name == "hw_frequency_request_hertz" and lb.get("hw_frequency_domain") == "gpu":
            c["freq_req"] = round(v / 1e6)
        elif name == "hw_status" and v == 1 and lb.get("hw_state") not in ("ok", None):
            key = "throttle" if lb.get("hw_type") == "frequency" else "health"
            c[key] = ", ".join(x for x in (c.get(key), lb["hw_state"]) if x)
    return {p: c for p, c in cards.items() if "name" in c or "mem_total" in c} or None


def intel_cards() -> list[tuple[str, str]]:
    """(pci, sysfs device dir) of every card on the xe or i915 driver, in PCI order."""
    out = {}
    for card in glob.glob("/sys/class/drm/card[0-9]*"):
        if "-" in os.path.basename(card):
            continue
        dev = os.path.realpath(os.path.join(card, "device"))
        if os.path.basename(os.path.realpath(os.path.join(dev, "driver"))) in ("xe", "i915"):
            out[os.path.basename(dev)] = dev
    return sorted(out.items())


def integrated(pci: str, root: str = "/sys/bus/pci/devices") -> bool:
    """Whether the card is the processor's own graphics: it sits on the PCI root itself, a card behind a PCIe port."""
    try:
        return os.path.basename(os.path.dirname(os.path.realpath(os.path.join(root, pci)))).startswith("pci")
    except OSError:
        return False


_BDF = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")
GEN = {"2.5": 1, "5.0": 2, "8.0": 3, "16.0": 4, "32.0": 5, "64.0": 6}
LANE_GBPS = {1: 0.25, 2: 0.5, 3: 0.985, 4: 1.969, 5: 3.938, 6: 7.563}   # one lane's usable GB/s per direction


def link_info(pci: str, root: str = "/sys/bus/pci/devices") -> dict:
    """The card's PCIe link as negotiated with the board, from sysfs: the slowest real link between the root port and
    the card (a discrete Arc sits behind its own switch, whose 2.5 GT/s x1 ports are virtual and are skipped), and
    what the card itself can do (its switch's upstream port).  xpumd's pci_link_gen/pci_lanes are the latter only."""
    try:
        p = os.path.realpath(os.path.join(root, pci))
    except OSError:
        return {}
    links = []   # (bdf, cur gen, cur width, max gen, max width), card first
    while _BDF.fullmatch(os.path.basename(p)):
        cs, cw = _rd(os.path.join(p, "current_link_speed"), str), _rd(os.path.join(p, "current_link_width"))
        ms, mw = _rd(os.path.join(p, "max_link_speed"), str), _rd(os.path.join(p, "max_link_width"))
        g, mg = GEN.get((cs or "").split(" ")[0]), GEN.get((ms or "").split(" ")[0])
        if g and cw and mg and mw:
            links.append((os.path.basename(p), g, cw, mg, mw))
        p = os.path.dirname(p)
    real = [x for x in links if (x[3], x[4]) != (1, 1)]
    if not real:
        return {}
    slow = min(real, key=lambda x: LANE_GBPS[x[1]] * x[2])
    card = max(real[:-1] or real, key=lambda x: LANE_GBPS[x[3]] * x[4])   # the card's ports (all but the root port)
    out = {"link_gen": slow[1], "link_width": slow[2], "link_gbps": round(LANE_GBPS[slow[1]] * slow[2], 1),
           "link_max_gen": card[3], "link_max_width": card[4], "link_root": real[-1][0]}
    rp = real[-1]
    out["link_slot_gen"], out["link_slot_width"] = rp[3], rp[4]   # what the board's port allows
    return out


class _Fallback:
    """sysfs + fdinfo: power from the energy counter, load from this user's DRM clients' cycles."""

    def __init__(self):
        self.energy: dict = {}
        self.cycles: dict = {}
        self.vram: dict = {}

    def _busy(self) -> dict:
        now = {}
        for f in glob.glob("/proc/[0-9]*/fdinfo/*"):
            try:
                with open(f, errors="replace") as fh:
                    text = fh.read()
            except OSError:
                continue
            if "drm-driver:\txe" not in text:
                continue
            kv = {}
            for line in text.splitlines():
                k, _, v = line.partition(":")
                kv.setdefault(k, v.strip())
            try:
                busy = sum(int(kv.get(f"drm-cycles-{e}", "0")) / int(kv.get(f"drm-engine-capacity-{e}", "1") or 1)
                           for e in ("rcs", "ccs"))
                total = int(kv.get("drm-total-cycles-ccs") or kv.get("drm-total-cycles-rcs") or 0)
            except ValueError:
                continue
            if kv.get("drm-client-id") and kv.get("drm-pdev") and total:
                vram = sum(int(v.split()[0]) * 1024 for k, v in kv.items()
                           if k.startswith("drm-resident-vram") and v.split()[0].isdigit())
                now[(f.split("/")[2], kv["drm-client-id"])] = (kv["drm-pdev"], busy, total, vram)
        prev, self.cycles = self.cycles, now
        self.vram = {}   # pci -> bytes resident in VRAM over this user's DRM clients (sysfs has no card-wide figure)
        for (_, _), (pci, _, _, vram) in now.items():
            self.vram[pci] = self.vram.get(pci, 0) + vram
        used: dict = {}
        span: dict = {}
        for key, (pci, b, t, _) in now.items():
            if key in prev and t > prev[key][2]:
                used[pci] = used.get(pci, 0) + max(0, b - prev[key][1])
                span[pci] = max(span.get(pci, 0), t - prev[key][2])
        return {pci: round(max(0.0, min(100.0, 100 * used[pci] / span[pci])), 1) for pci in span}

    def read(self) -> dict:
        now = time.monotonic()
        busy = self._busy()
        cards = {}
        for pci, dev in intel_cards():
            did = (_rd(os.path.join(dev, "device"), str) or "").replace("0x", "")
            c = {"pci": pci, "name": NAMES.get(did, f"Intel GPU {did or '?'}"), "device_id": did}
            hw = (glob.glob(os.path.join(dev, "hwmon", "hwmon*")) or [None])[0]
            gt = os.path.join(dev, "tile0", "gt0")
            energy = _rd(os.path.join(hw, "energy1_input")) if hw else None
            prev = self.energy.get(pci)
            self.energy[pci] = (now, energy)
            if prev and now > prev[0] and energy is not None and prev[1] is not None and energy >= prev[1]:
                c["power"] = round((energy - prev[1]) / 1e6 / (now - prev[0]), 1)
            if pci in busy:
                c["busy"] = c["compute"] = busy[pci]
            if self.vram.get(pci):
                c["mem_used"] = float(self.vram[pci])
            if hw:
                temps = {}
                for f in glob.glob(os.path.join(hw, "temp*_input")):
                    v = _rd(f)
                    if v:
                        temps[_rd(f.replace("_input", "_label"), str) or ""] = v / 1000
                vram = [v for k, v in temps.items() if k.startswith("vram")]
                c["temp"] = temps.get("pkg", max(temps.values()) if temps else None)
                c["mem_temp"] = max(vram) if vram else None
            c["freq"] = _rd(os.path.join(gt, "freq0", "act_freq"))
            c["freq_max"] = _rd(os.path.join(gt, "freq0", "max_freq"))
            if _rd(os.path.join(gt, "freq0", "throttle", "status")) == 1:
                c["throttle"] = _rd(os.path.join(gt, "freq0", "throttle", "reasons"), str) or "throttled"
            c.update(link_info(pci))
            cards[pci] = c
        return cards


def layer_roles(config_path: str | None, first_pci: str | None, cards: list[str]) -> dict:
    """pci -> what the text model runs on it, from the run config's --layer-split N / --split-device PCI."""
    if not config_path:
        return {}
    try:
        with open(config_path) as f:
            cfg = json.load(f)
    except (OSError, ValueError):
        return {}
    args = [str(a) for a in cfg.get("args") or []]

    def arg(flag):
        return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None
    split, dev = arg("--layer-split"), arg("--split-device")
    # XeWay: a one-card config names its card (gpu_pci); without it the first card below would be taken for it
    pin = str(cfg.get("gpu_pci") or "")
    if not first_pci and pin:
        first_pci = pin if pin.count(":") == 2 else f"0000:{pin}"
    if dev and dev.count(":") == 1:
        dev = f"0000:{dev}"
    # the text engine's first card: the server's, else the first card that is not the split's later one (a card
    # behind a PCIe port before the processor's own graphics, which Level Zero lists after the cards)
    first = first_pci if first_pci in cards else next((p for p in sorted(cards, key=integrated) if p != dev), None)
    if not first:
        return {}
    if not (split and split.isdigit() and dev):
        return {first: {"role": "text", "layers": "all"}}
    return {first: {"role": "text", "layers": f"0-{int(split) - 1}", "stage": 0},
            dev: {"role": "text", "layers": f"{split}-end", "stage": 1}}


class Sampler:
    def __init__(self):
        self.lock = threading.Lock()
        self.fallback = _Fallback()
        self.hist: dict = {}       # pci -> {series: [values]}
        self.prev_io: dict = {}    # pci -> (t, rx, tx)
        self.links: dict = {}      # pci -> link_info(), read again every 30 s
        self.links_at = -1e9
        self.last = None           # (source, {pci: card})
        self.last_poll = 0.0
        self.thread = None
        self.started = time.time()

    def _sample(self):
        cards = from_xpumd()
        source = "xpumd"
        if not cards:
            cards, source = self.fallback.read(), "sysfs"
        now = time.monotonic()
        if now - self.links_at > 30:
            self.links = {pci: link_info(pci) for pci in cards}
            self.links_at = now
        for pci, c in cards.items():
            link = self.links.get(pci) or {}
            for k, v in link.items():
                if k in ("link_max_gen", "link_max_width") and c.get(k):
                    continue
                c[k] = v
            if link.get("link_gbps"):
                c["pcie_max"] = link["link_gbps"] * 1e9
            c.pop("pcie_util", None)
            rx, tx = c.pop("_rx", None), c.pop("_tx", None)
            prev = self.prev_io.get(pci)
            if rx is not None and tx is not None:
                if prev and now > prev[0] and rx >= prev[1] and tx >= prev[2]:
                    c["pcie_rx"] = (rx - prev[1]) / (now - prev[0])
                    c["pcie_tx"] = (tx - prev[2]) / (now - prev[0])
                self.prev_io[pci] = (now, rx, tx)
            h = self.hist.setdefault(pci, {k: [] for k in SERIES})
            for k in SERIES:
                v = c.get(k)
                h[k].append(round(v, 3) if isinstance(v, float) else v)
                del h[k][:-HISTORY]
        with self.lock:
            self.last = (source, cards)

    def _run(self):
        while time.time() - self.last_poll < IDLE_STOP_S:
            t0 = time.monotonic()
            try:
                self._sample()
            except Exception:  # noqa: BLE001 - a bad sample must not kill the sampler
                pass
            time.sleep(max(0.05, 1.0 - (time.monotonic() - t0)))
        with self.lock:
            self.thread = None

    def snapshot(self, config_path: str | None = None, first_pci: str | None = None) -> dict:
        self.last_poll = time.time()
        with self.lock:
            if self.thread is None:
                self.thread = threading.Thread(target=self._run, name="xpu-stats", daemon=True)
                self.thread.start()
                fresh = True
            else:
                fresh = False
        if fresh and self.last is None:
            self._sample()
        with self.lock:
            source, cards = self.last or ("none", {})
            order = sorted(cards)
            roles = layer_roles(config_path, first_pci, order)
            # the processor's own graphics beside cards: shown only when it runs something of this server's (it
            # serves nothing otherwise, and leaving it out keeps xeN the Nth card, as Level Zero counts them)
            if any(not integrated(p) for p in order):
                order = [p for p in order if not integrated(p) or p in roles]
            out = []
            for i, pci in enumerate(order):
                c = dict(cards[pci])
                c["index"] = i
                c.update(roles.get(pci, {}))
                out.append(c)
            hist = {pci: {k: list(v) for k, v in self.hist.get(pci, {}).items()} for pci in order}
        return {"source": source, "xpumd": XPUMD_URL if source == "xpumd" else None, "time": time.time(),
                "interval_s": 1, "cards": out, "history": hist}


def xeway_info(root) -> dict:
    """XeWay's name and version for the web pages (GET /api/xeway), from the release's BUILDINFO
    ("release:      xeway-r5 (2026-11-26T10:31:07-05:00)", "engine says:  xestrata xe0.2.20-1"); a source tree has none."""
    out = {"name": "XeWay", "release": None, "version": None, "built": None, "engine": None}
    # XeWay's own version ("1.0.1"), which xeway passes when it starts the server, over the release ("r12-qwen4")
    own = (envvars.get("XEWAY_VERSION") or envvars.get("XPUWAY_VERSION") or "").strip() or None   # (the name before 2026-12-07)
    try:
        with open(os.path.join(str(root), "BUILDINFO")) as f:
            text = f.read()
    except OSError:
        out["version"] = own
        return out
    m = re.search(r"^release:\s+(\S+)(?:\s+\(([^)]*)\))?", text, re.M)
    if m:
        out["release"], out["built"] = m.group(1), m.group(2)
        out["version"] = m.group(1).removeprefix("xeway-").removeprefix("xpuway-")   # (releases named before 2026-12-07)
    m = re.search(r"^engine says:\s+(?:\S+\s+)?(\S+)\s*$", text, re.M)
    if m:
        out["engine"] = m.group(1)
    out["version"] = own or out["version"]
    return out


SAMPLER = Sampler()


def snapshot(config_path: str | None = None, first_pci: str | None = None) -> dict:
    return SAMPLER.snapshot(config_path, first_pci)


if __name__ == "__main__":   # python3 serve/xpu_stats.py [config.json]: one reading, as /api/xpu returns it
    import sys
    s = snapshot(sys.argv[1] if len(sys.argv) > 1 else None)
    time.sleep(1.2)
    s = snapshot(sys.argv[1] if len(sys.argv) > 1 else None)
    s.pop("history")
    print(json.dumps(s, indent=1))
