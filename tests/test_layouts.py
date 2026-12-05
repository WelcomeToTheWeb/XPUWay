"""xpuway's layouts and fit figures, without a GPU: the cards and the layer count are given.
Run: python3 -m unittest discover -s tests"""
import importlib.machinery
import importlib.util
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.argv = ["xpuway"]
_loader = importlib.machinery.SourceFileLoader("xpuway_cli", str(ROOT / "xpuway"))
_spec = importlib.util.spec_from_loader("xpuway_cli", _loader)
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)

A, B = "0000:03:00.0", "0000:07:00.0"
GiB = 2 ** 30


def base_cfg(images=False):
    cfg = {"exe": "/r/engine/strata", "gpu_pci": A, "parallel": 2,
           "args": ["--native", "/m/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", "--max-context", "131072",
                    "--expert-profile-save", "/s/expert-profile-x.bin", "--conversation-save", "/s/conv-save-x",
                    "--vram-reserve-mib", "5632" if images else "512", "--vision"],
           "env": {"STRATA_PIPED_MTP": "0"}, "xpuway": {"family": "qwen4-35b-unsloth"}}
    if images:
        cfg["images"] = {"quant": "Q8_0"}
    return cfg


class Layouts(unittest.TestCase):
    def setUp(self):
        self.cards, self.layers = X._intel_cards, X.model_layers
        X._intel_cards = lambda: [(A, "/sys/a"), (B, "/sys/b")]
        X.model_layers = lambda cfg: 40

    def tearDown(self):
        X._intel_cards, X.model_layers = self.cards, self.layers

    def test_replicas_like_the_hand_made_config(self):
        cfg = X.layout_cfg(base_cfg(images=True), "replicas")
        self.assertEqual([r["gpus"] for r in cfg["replicas"]], [[A], [B]])
        self.assertEqual(cfg["replicas"][0]["args"][:4], ["--batch", "2", "--vram-reserve-mib", "5632"])
        self.assertEqual(cfg["replicas"][1]["args"][:4], ["--batch", "2", "--vram-reserve-mib", "512"])
        self.assertIsNone(X.arg_of(cfg, "--expert-profile-save"))
        self.assertEqual(X.layout_of(cfg)["layout"], "replicas")

    def test_split_at_a_point(self):
        cfg = X.layout_cfg(base_cfg(), "split", split_at=20)
        self.assertEqual((X.arg_of(cfg, "--layer-split"), X.arg_of(cfg, "--split-device")), ("20", B))
        self.assertEqual(cfg["env"]["ONEAPI_DEVICE_SELECTOR"], "level_zero:0,1")
        self.assertEqual(X.gpus_of(cfg), 2)
        self.assertEqual(X.layout_of(cfg), {"layout": "split", "split_at": 20, "helper_mib": None})
        self.assertTrue(X.arg_of(cfg, "--expert-profile-save").endswith("-split.bin"))
        with self.assertRaises(ValueError):
            X.layout_cfg(base_cfg(), "split", split_at=40)

    def test_helper_card(self):
        cfg = X.layout_cfg(base_cfg(), "helper", helper_mib=6000)
        self.assertEqual(X.arg_of(cfg, "--expert-cache-device1"), "6000")
        self.assertEqual(X.layout_of(cfg)["layout"], "helper")
        moved = X.layout_cfg(dict(base_cfg(), gpu_pci=B), "helper")      # its model moves to the first card
        self.assertEqual(moved["gpu_pci"], A)
        self.assertEqual(X.undo_layout(moved)["gpu_pci"], B)

    def test_each_layout_undoes(self):
        for lay, kw in (("replicas", {}), ("split", {"split_at": 12}), ("helper", {})):
            orig = base_cfg(images=True)
            back = X.undo_layout(X.layout_cfg(orig, lay, **kw))
            rest = lambda c: {k: v for k, v in c.items() if k != "args"}      # noqa: E731
            self.assertEqual(rest(back), rest(orig), lay)
            self.assertEqual(sorted(back["args"]), sorted(orig["args"]), lay)
        one = X.layout_cfg(X.layout_cfg(base_cfg(), "split", split_at=20), "replicas")
        self.assertIsNone(X.arg_of(one, "--layer-split"))      # a new layout replaces the last one

    def test_cli_names_the_layouts(self):
        self.assertEqual(X.LAYOUTS, ("one", "split", "replicas", "helper"))


class Fit(unittest.TestCase):
    def test_atomicchat_token_table_per_quant(self):
        e = next(f for f in X.CATALOG if f["family"] == "qwen4-35b-atomicchat")
        n = "Qwen4-35B-A3B-Uncensored-{}.gguf"
        self.assertAlmostEqual(X.ple_bytes(e, n.format("AD-IQ3_S"), 0) / GiB, 10.73, 2)
        self.assertAlmostEqual(X.ple_bytes(e, n.format("AD-Q4_K_M"), 0) / GiB, 13.11, 2)
        self.assertAlmostEqual(X.ple_bytes(e, n.format("AD-Q6_K-00001-of-00002"), 0) / GiB, 20.27, 2)

    def host(self):
        return {"cards": 2, "vram": 64 * GiB, "ram": 96 * GiB, "card_vram": 32 * GiB, "vram_use": 61 * GiB,
                "ram_use": 84 * GiB}

    def test_two_cards_split_count_both(self):
        e = next(f for f in X.CATALOG if f["family"] == "qwen4-35b-unsloth")
        need = {"family": e, "resident": int(35.6 * GiB), "download": 0, "conv_cache": 0}
        one = X.fit(need, X.host_for(self.host(), 1), 131072, 2)
        split = X.fit(need, {**self.host(), "split": True}, 131072, 2)
        self.assertGreater(one["over"], 0)
        self.assertEqual(split["tier"], 0)

    def test_plain_gguf_holds_its_rest_in_ram(self):
        e = next(f for f in X.CATALOG if f["family"] == "qwen36-heretic")
        need = {"family": e, "resident": int(35.2 * GiB), "download": 0, "conv_cache": 0}
        ft = X.fit(need, X.host_for(self.host(), 1), 65536, 1)
        self.assertLess(ft["tier"], 2, ft["words"])
        self.assertTrue(ft["fits"])

    def test_model_label(self):
        m = {"id": "xpuway-qwen4-35b-a3b-ud-iq3-xxs-2gpu",
             "cfg": json.loads(json.dumps(base_cfg())) | {"aliases": ["WebAI"]}}
        self.assertEqual(X.model_label(m), ("WebAI · Qwen4-35B-A3B (Unsloth UD) UD-IQ3_XXS", "2 cards"))


if __name__ == "__main__":
    unittest.main()


class RouterSetting(unittest.TestCase):
    """The router's setting and the port a server really listens on (no process is started)."""
    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.saved = X.ROUTER_FILE, X.servers, X.port_busy, X.PORT_OVERRIDE
        X.ROUTER_FILE = Path(self.tmp.name) / "router.json"
        X.PORT_OVERRIDE = None

    def tearDown(self):
        X.ROUTER_FILE, X.servers, X.port_busy, X.PORT_OVERRIDE = self.saved
        self.tmp.cleanup()

    def cfg(self, port, network=True):
        return {"xpuway": {"port": port, "network": network}}

    def test_off_by_default(self):
        self.assertEqual(X.router_settings(), {"on": False, "port": 32123, "network": True})
        self.assertEqual(X.serve_port(self.cfg(32123)), 32123)
        self.assertEqual(X.serve_host(self.cfg(32123)), "0.0.0.0")
        self.assertEqual(X.router_words(), "router off")

    def test_server_on_its_port_moves_behind_it(self):
        X.save_router(on=True)
        self.assertEqual((X.serve_port(self.cfg(32123)), X.serve_host(self.cfg(32123))), (33123, "127.0.0.1"))
        # another port keeps its own address: clients that use it directly go on working
        self.assertEqual((X.serve_port(self.cfg(32124)), X.serve_host(self.cfg(32124))), (32124, "0.0.0.0"))
        X.save_router(port=32124)
        self.assertEqual(X.serve_port(self.cfg(32124)), 33124)
        self.assertEqual(X.serve_port(self.cfg(32123)), 32123)

    def test_blocker_names_the_server(self):
        X.save_router(on=True)
        X.port_busy = lambda p: True
        X.servers = lambda: [{"id": "xpuway-nope", "port": 32123}]
        self.assertIn("still listens on port 32123: restart it", X.router_blocker())
        X.servers = lambda: []
        self.assertEqual(X.router_blocker(), "port 32123 is taken by another program")
        X.port_busy = lambda p: False
        self.assertEqual(X.router_blocker(), "")

    def test_bad_file_falls_back(self):
        X.ROUTER_FILE.write_text("{not json")
        self.assertFalse(X.router_settings()["on"])
        X.ROUTER_FILE.write_text(json.dumps({"on": True, "port": 99999}))
        self.assertEqual(X.router_settings()["port"], 32123)
