"""The n-gram table setting (disk | ram): config, layouts, RAM figures, presets and the web/bench toggle, without a GPU.
Run: python3 -m unittest discover -s tests"""
import importlib.machinery
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.argv = ["xeway"]
_loader = importlib.machinery.SourceFileLoader("xeway_cli", str(ROOT / "xeway"))
_spec = importlib.util.spec_from_loader("xeway_cli", _loader)
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)
sys.path.insert(0, str(ROOT))
import xeway_bench as B  # noqa: E402

A, C = "0000:03:00.0", "0000:07:00.0"
GiB = 2 ** 30


def qwen4_cfg(ple="/m/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"):
    a = ["--native", "/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "--max-context", "131072",
         "--expert-profile-save", "/s/expert-profile-x.bin", "--conversation-save", "/s/conv-save-x",
         "--vram-reserve-mib", "512", "--vision"]
    if ple:
        a += ["--ple-gguf", ple]
    return {"exe": "/r/engine/strata", "gpu_pci": A, "parallel": 2, "args": a, "env": {},
            "xeway": {"family": "qwen4-35b-unsloth"}}


class PleSetting(unittest.TestCase):
    def setUp(self):
        self.cards, self.layers = X._intel_cards, X.model_layers
        X._intel_cards = lambda: [(A, "/sys/a"), (C, "/sys/b")]
        X.model_layers = lambda cfg: 40
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "m.json"

    def tearDown(self):
        X._intel_cards, X.model_layers = self.cards, self.layers
        self.tmp.cleanup()

    def model(self, cfg):
        self.path.write_text(json.dumps(cfg, indent=2))
        return {"id": "m", "path": str(self.path), "cfg": cfg}

    def test_mode_of_a_config(self):
        self.assertIsNone(X.ple_mode(qwen4_cfg(ple=None)))          # no table: no setting
        self.assertEqual(X.ple_mode(qwen4_cfg()), "disk")
        cfg = qwen4_cfg()
        cfg["args"] += ["--ple-io", "ram"]
        self.assertEqual(X.ple_mode(cfg), "ram")
        cfg["args"][-1] = "mmap"                                     # another engine choice reads as disk
        self.assertEqual(X.ple_mode(cfg), "disk")

    def test_save_ram_then_disk(self):
        m = self.model(qwen4_cfg())
        X.save_ple(m, "ram")
        on_disk = json.loads(self.path.read_text())
        self.assertEqual(X.arg_of(on_disk, "--ple-io"), "ram")
        self.assertEqual(m["cfg"], on_disk)
        X.save_ple(m, "ram")                                         # twice: one flag
        self.assertEqual(json.loads(self.path.read_text())["args"].count("--ple-io"), 1)
        X.save_ple(m, "disk")
        self.assertNotIn("--ple-io", json.loads(self.path.read_text())["args"])
        self.assertEqual(json.loads(self.path.read_text())["args"], qwen4_cfg()["args"])

    def test_refusals(self):
        with self.assertRaises(ValueError):
            X.save_ple(self.model(qwen4_cfg()), "ssd")
        with self.assertRaises(ValueError):
            X.save_ple(self.model(qwen4_cfg(ple=None)), "ram")

    def test_layouts_keep_it(self):
        cfg = qwen4_cfg()
        cfg["args"] += ["--ple-io", "ram"]
        for lay in ("split", "replicas", "helper"):
            out = X.layout_cfg(json.loads(json.dumps(cfg)), lay)
            self.assertEqual(X.ple_mode(out), "ram", lay)
            back = X.layout_cfg(out, "one")
            self.assertEqual(X.ple_mode(back), "ram", f"{lay} -> one")

    def test_ram_figures(self):
        cfg = qwen4_cfg()
        need = {"ple": 10 * GiB}
        self.assertEqual(X.ple_ram(cfg, need), 0)                    # read from disk: no RAM
        cfg["args"] += ["--ple-io", "ram"]
        self.assertEqual(X.ple_ram(cfg, need), 10 * GiB)
        cfg["replicas"] = [{"gpus": [A]}, {"gpus": [C]}]             # a copy per card: a table each
        self.assertEqual(X.ple_ram(cfg, need), 20 * GiB)
        f = Path(self.tmp.name) / "t.gguf"                           # no family figure: the table's file
        f.write_bytes(b"x" * 4096)
        one = qwen4_cfg(ple=str(f))
        one["args"] += ["--ple-io", "ram"]
        self.assertEqual(X.ple_ram(one, None), 4096)
        self.assertEqual(X.start_ram(one, None) - X.start_ram(qwen4_cfg(ple=str(f)), None), 4096)

    def test_preset_carries_it(self):
        cfg = qwen4_cfg()
        cfg["args"] += ["--ple-io", "ram"]
        self.assertIn("ple", X.PRESET_KEYS)
        self.assertEqual(X.preset_of(self.model(cfg))["ple"], "ram")
        self.assertNotIn("ple", X.preset_of(self.model(qwen4_cfg(ple=None))))


class PleToggle(unittest.TestCase):
    def fake(self, mode):
        return types.SimpleNamespace(
            layout_choices=lambda m: (["one"], ""), layout_of=lambda cfg: {"layout": "one"},
            release_has=lambda cfg, f: False, gpu_choices=lambda cfg, need, host: ([1], ""),
            model_need=lambda m: None, host_memory=lambda: {}, layout_style=lambda cfg: "one",
            gpus_of=lambda cfg: 1, par_of=lambda cfg: 2, ctx_of=lambda cfg: 131072, arg_of=lambda cfg, f: None,
            shared_on=lambda cfg: False, CONCURRENCY=[1, 2], CONTEXTS=[131072], KV_TYPES=("int8",),
            LAYOUT_WORDS={}, fmt_ctx=lambda c: "128K", ple_mode=lambda cfg: mode,
            PLE_MODES=X.PLE_MODES, PLE_WORDS=X.PLE_WORDS)

    def test_offered_with_a_table_only(self):
        m = {"id": "m", "cfg": {}}
        self.assertNotIn("ple", [t["key"] for t in B.toggles(self.fake(None), m)])
        tg = next(t for t in B.toggles(self.fake("disk"), m) if t["key"] == "ple")
        self.assertEqual((tg["values"], tg["current"]), (["disk", "ram"], "disk"))
        self.assertEqual(tg["words"][json.dumps("ram")], "held in RAM")
        vs = B.compare_variants(self.fake("disk"), m, "ple", ["ram"])
        self.assertEqual([v["settings"] for v in vs], [{}, {"ple": "ram"}])

    def test_parse(self):
        self.assertEqual(B.parse_value("ple", "RAM"), "ram")
        with self.assertRaises(ValueError):
            B.parse_value("ple", "vram")


if __name__ == "__main__":
    unittest.main()
