"""xeway's layouts and fit figures, without a GPU: the cards and the layer count are given.
Run: python3 -m unittest discover -s tests"""
import contextlib
import importlib.machinery
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.argv = ["xeway"]
_loader = importlib.machinery.SourceFileLoader("xeway_cli", str(ROOT / "xeway"))
_spec = importlib.util.spec_from_loader("xeway_cli", _loader)
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)

A, B = "0000:03:00.0", "0000:07:00.0"
GiB = 2 ** 30


def base_cfg(images=False):
    cfg = {"exe": "/r/engine/strata", "gpu_pci": A, "parallel": 2,
           "args": ["--native", "/m/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", "--max-context", "131072",
                    "--expert-profile-save", "/s/expert-profile-x.bin", "--conversation-save", "/s/conv-save-x",
                    "--vram-reserve-mib", "5632" if images else "512", "--vision"],
           "env": {"STRATA_PIPED_MTP": "0"}, "xeway": {"family": "qwen4-35b-unsloth"}}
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
        self.assertEqual(X.layout_of(cfg), {"layout": "split", "split_at": 20, "helper_mib": None, "cards": [A, B]})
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
        self.assertEqual(X.LAYOUTS, ("one", "split", "tensor", "replicas", "helper"))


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
        m = {"id": "xeway-qwen4-35b-a3b-ud-iq3-xxs-2gpu",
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
        return {"xeway": {"port": port, "network": network}}

    def test_off_by_default(self):
        self.assertEqual(X.router_settings(), {"on": False, "port": 32123, "network": True, "bench_lan": False})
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
        X.servers = lambda: [{"id": "xeway-nope", "port": 32123}]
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


class QuantFitPrefersLessRam(unittest.TestCase):
    """A quant that needs RAM on one card and on two shows the two-card row (less in RAM), not "1 card+RAM"."""

    def test_two_cards_plus_ram_beats_one_card_plus_ram(self):
        sys.path.insert(0, str(ROOT))
        from xeway_tui import model as M
        e = next(v for g in X.GROUPS for v in X.variants(g[0]) if v.get("arch") == "qwen")
        host = {"cards": 2, "card_vram": 32 * GiB, "vram": 64 * GiB, "vram_use": 61 * GiB, "ram": 92 * GiB,
                "ram_use": 84 * GiB}
        ft = M.quant_fit(X, e, {"label": "Q3", "resident": int(56.5 * GiB), "download": 0}, host)
        self.assertEqual(ft["gpus"], 2)
        self.assertEqual(ft["short"], "2 cards+RAM")
        small = M.quant_fit(X, e, {"label": "Q1", "resident": 35 * GiB, "download": 0}, host)
        self.assertEqual((small["gpus"], small["short"]), (2, "2 cards"))

    def test_gpu_first_on_any_host(self):
        """Whatever the mix of cards and RAM: a quant that needs RAM on one card goes on all the cards when they hold
        more of it, and one that fits one card's VRAM stays on one card."""
        sys.path.insert(0, str(ROOT))
        from xeway_tui import model as M
        e = next(v for g in X.GROUPS for v in X.variants(g[0]) if v.get("arch") == "qwen")
        for n, card, ram in ((2, 16, 256), (2, 32, 32), (2, 32, 96), (4, 24, 64)):
            host = {"cards": n, "card_vram": card * GiB, "vram": n * card * GiB,
                    "vram_use": (n * card - 1.5 * n) * GiB, "ram": ram * GiB, "ram_use": (ram - 8) * GiB}
            for res in (40, 56, 77):
                ft = M.quant_fit(X, e, {"label": "q", "resident": res * GiB, "download": 0}, host)
                if ft["short"].endswith("+RAM"):         # part in RAM: every card holds as much as it can first
                    self.assertEqual(ft["gpus"], n, (n, card, ram, res, ft["short"]))
                elif ft["sym"] != "no" and ft["gpus"] > 2:   # all in VRAM: one card fewer would not hold it so
                    need = M.need_of(e, {"resident": res * GiB, "download": 0})
                    h = X.split_host(host, ft["gpus"] - 1)
                    c, q = X.recommend(need, h)
                    self.assertGreater(X.fit(need, h, c, q)["tier"], 0, (n, card, ram, res, ft["short"]))


C, D = "0000:0b:00.0", "0000:0f:00.0"


class ManyCards(unittest.TestCase):
    """Layouts and fit on a machine with four cards: a split or a copy per card over any of them."""
    def setUp(self):
        self.cards, self.layers = X._intel_cards, X.model_layers
        X._intel_cards = lambda: [(A, "/sys/a"), (B, "/sys/b"), (C, "/sys/c"), (D, "/sys/d")]
        X.model_layers = lambda cfg: 48

    def tearDown(self):
        X._intel_cards, X.model_layers = self.cards, self.layers

    def test_split_points(self):
        self.assertEqual(X.even_split(48, 3), [16, 32])
        self.assertEqual(X.even_split(40, 2), [20])
        self.assertEqual(X.split_list("16, 32"), [16, 32])
        self.assertEqual(X.split_list(24), [24])
        self.assertEqual(X.split_list("auto"), [])
        self.assertTrue(X.split_error([16], 48, 3))          # three cards need two points
        self.assertTrue(X.split_error([32, 16], 48, 3))      # they rise
        self.assertTrue(X.split_error([16, 48], 48, 3))      # inside the model
        self.assertEqual(X.split_error([16, 32], 48, 3), "")

    def test_split_over_three_of_four(self):
        cfg = X.layout_cfg(base_cfg(), "split", cards=[A, C, D])
        self.assertEqual(X.arg_of(cfg, "--layer-split"), "16,32")
        self.assertEqual(X.arg_of(cfg, "--split-device"), f"{C},{D}")
        self.assertEqual(cfg["env"]["ONEAPI_DEVICE_SELECTOR"], "level_zero:0,2,3")
        self.assertEqual(X.gpus_of(cfg), 3)
        self.assertEqual(X.cards_of(cfg), [A, C, D])
        lay = X.layout_of(cfg)
        self.assertEqual((lay["layout"], lay["split_at"], lay["cards"]), ("split", "16,32", [A, C, D]))
        self.assertTrue(X.arg_of(cfg, "--expert-profile-save").endswith("-split3.bin"))
        given = X.layout_cfg(base_cfg(), "split", cards=["xe1", "xe3"], split_at=30)
        self.assertEqual((X.arg_of(given, "--layer-split"), given["gpu_pci"]), ("30", B))
        with self.assertRaises(ValueError):
            X.layout_cfg(base_cfg(), "split", cards=[A, B, C], split_at=20)     # one point for three cards

    def test_default_layout_takes_every_card(self):
        cfg = X.layout_cfg(dict(base_cfg(), gpu_pci=C), "split")
        self.assertEqual(X.cards_of(cfg), [A, B, C, D])
        self.assertEqual(cfg["gpu_pci"], C)                  # its own card keeps the first share
        self.assertEqual(X.arg_of(cfg, "--layer-split"), "12,24,36")

    def test_replicas_on_some_cards(self):
        cfg = X.layout_cfg(base_cfg(), "replicas", cards=[B, D])
        self.assertEqual([r["gpus"] for r in cfg["replicas"]], [[B], [D]])
        self.assertEqual(X.cards_of(cfg), [B, D])            # the others stay free for another model
        three = X.layout_cfg(base_cfg(), "replicas", cards=[A, B, C])
        self.assertEqual(len(three["replicas"]), 3)

    def tensor_cfg(self, cards=None, gpu=A):
        miss, need = X.tp_missing, X.model_need
        X.tp_missing, X.model_need = (lambda cfg: []), (lambda m: {"resident": 20 * GiB})
        try:
            base = dict(base_cfg(), gpu_pci=gpu)
            base["args"] += ["--pack", "/p/pack", "--mtp", "/p/pack/mtp-rt"]
            return X.layout_cfg(base, "tensor", cards=cards)
        finally:
            X.tp_missing, X.model_need = miss, need

    def test_tensor_pairs_on_four_cards(self):
        cfg = self.tensor_cfg()
        self.assertEqual([r["gpus"] for r in cfg["replicas"]], [[A, B], [C, D]])
        self.assertEqual((cfg["gpu_pci"], X.arg_of(cfg, "--tp-device")), (A, B))   # the first pair's, the server
        self.assertNotIn("ONEAPI_DEVICE_SELECTOR", cfg["env"])                     # scopes each pair itself
        self.assertIs(cfg["replica_shared_arena"], False)
        self.assertIsNone(X.arg_of(cfg, "--expert-profile-save"))
        self.assertEqual([r["args"][1].rsplit("/", 1)[1] for r in cfg["replicas"]],
                         ["expert-profile-x-tensor-p0.bin", "expert-profile-x-tensor-p1.bin"])
        self.assertEqual(X.layout_of(cfg)["layout"], "tensor")
        self.assertEqual(X.layout_of(cfg)["cards"], [A, B, C, D])
        self.assertEqual(X.cards_of(cfg), [A, B, C, D])
        self.assertEqual(X.gpus_of(cfg), 4)
        self.assertEqual(X.par_words(cfg), "2+2")
        back = X.undo_layout(cfg)
        want = base_cfg()["args"] + ["--pack", "/p/pack", "--mtp", "/p/pack/mtp-rt"]
        self.assertEqual(sorted(back["args"]), sorted(want))
        for k in ("replicas", "replica_shared_arena"):
            self.assertNotIn(k, back)
        self.assertEqual(back["env"], base_cfg()["env"])

    def test_tensor_on_two_of_four_is_one_pair(self):
        cfg = self.tensor_cfg(cards=[C, D])
        self.assertNotIn("replicas", cfg)
        self.assertEqual((cfg["gpu_pci"], X.arg_of(cfg, "--tp-device")), (C, D))
        self.assertEqual(cfg["env"]["ONEAPI_DEVICE_SELECTOR"], "level_zero:2,3")
        self.assertEqual(X.gpus_of(cfg), 2)
        self.assertEqual(X.cards_of(cfg), [C, D])

    def split_cfg(self):
        """A Flash-Next 2-card config: a split itself, its shared pass on, as the owner's."""
        cfg = {"exe": "/r/engine/strata", "gpu_pci": A, "parallel": 2, "layer_split": "24",
               "args": ["--native", "/m/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf", "--pack", "/p/pack",
                        "--mtp", "/mtp/rt", "--max-context", "131072", "--expert-profile-save", "/s/profile-x.bin",
                        "--resident-budget-gib", "14", "--vram-reserve-mib", "512", "--layer-split", "24",
                        "--split-device", B, "--vram-reserve-later-mib", "861", "--no-prefill-borrow"],
               "env": {"ONEAPI_DEVICE_SELECTOR": "level_zero:0,1", "STRATA_SHARE": "1", "STRATA_SHARE_PIECE": "1024",
                       "STRATA_PIPED_MTP": "1"},
               "xeway": {"family": "unsloth", "shared_restore": {"env": {"STRATA_SHARE": None}, "args": {}}}}
        return json.loads(json.dumps(cfg))

    def flash_next(self):
        return [mock.patch.object(X, "tp_missing", lambda cfg: []), mock.patch.object(X, "tp_release", lambda cfg: True),
                mock.patch.object(X, "model_need", lambda m: {"resident": 46.8 * GiB})]

    def test_flash_next_split_to_tensor_and_back(self):
        with contextlib.ExitStack() as st:
            [st.enter_context(p) for p in self.flash_next()]
            base = self.split_cfg()
            self.assertEqual(X.layout_choices({"id": "x", "cfg": base})[0], ["one", "split", "tensor"])
            cfg = X.layout_cfg(base, "tensor")
            self.assertEqual(X.layout_choices({"id": "x", "cfg": cfg})[0], ["one", "split", "tensor"])
        lay = X.layout_of(cfg)
        self.assertEqual((lay["layout"], lay["cards"]), ("tensor", [A, B]))
        self.assertEqual((X.layout_style(cfg), X.gpus_of(cfg), X.shared_on(cfg)), ("split", 2, False))
        for flag in ("--layer-split", "--split-device", "--vram-reserve-later-mib"):
            self.assertIsNone(X.arg_of(cfg, flag))
        self.assertNotIn("layer_split", cfg)
        self.assertNotIn("STRATA_SHARE", cfg["env"])
        self.assertEqual(X.arg_of(cfg, "--resident-budget-gib"), "26")
        self.assertEqual(X.arg_of(cfg, "--mtp"), "/p/pack-tp2-r0/mtp-rt")
        back = X.undo_layout(cfg)
        self.assertEqual(sorted(back.pop("args")), sorted(base.pop("args")))
        self.assertEqual(back, base)

    def test_flash_next_tensor_takes_no_other_layout_directly(self):
        with self.assertRaises(ValueError):
            X.layout_cfg(self.split_cfg(), "replicas")

    def test_flash_next_set_layout_round_trip(self):
        with tempfile.TemporaryDirectory() as d, contextlib.ExitStack() as st:
            [st.enter_context(p) for p in self.flash_next()]
            path = Path(d, "x.json")
            path.write_text(json.dumps(self.split_cfg()))
            m = {"id": "x", "path": str(path), "cfg": self.split_cfg()}
            X.set_layout(m, "tensor")
            self.assertEqual(X.layout_of(json.loads(path.read_text()))["layout"], "tensor")
            with mock.patch.object(X, "gpus_error", lambda *a: ""), mock.patch.object(X, "host_memory", lambda: {}):
                X.set_layout(m, "split")
            now = json.loads(path.read_text())
            self.assertEqual((X.layout_of(now)["layout"], X.arg_of(now, "--layer-split")), ("split", "24"))
            self.assertTrue(X.shared_on(now))
            self.assertEqual(now["env"]["STRATA_SHARE"], "1")

    def test_flash_next_not_offered_without_the_engine(self):
        with mock.patch.object(X, "tp_release", lambda cfg: False):
            self.assertEqual(X.layout_choices({"id": "x", "cfg": self.split_cfg()})[0], ["one", "split"])

    def test_tensor_keeps_pictures_and_video(self):
        miss, need = X.tp_missing, X.model_need
        X.tp_missing, X.model_need = (lambda cfg: []), (lambda m: {"resident": 20 * GiB})
        try:
            base = dict(base_cfg(images=True), vision={"mmproj": "/m/mmproj.gguf", "video": {"enabled": True}})
            base["args"] += ["--pack", "/p/pack", "--mtp", "/p/pack/mtp-rt"]
            cfg = X.layout_cfg(base, "tensor", cards=[A, B])
        finally:
            X.tp_missing, X.model_need = miss, need
        self.assertIn("--vision", cfg["args"])
        self.assertEqual(X.vision_mode(cfg), "video")
        self.assertNotIn("images", cfg)                      # the image generator stays off on tensor
        self.assertEqual(X.arg_of(cfg, "--vram-reserve-mib"), "512")    # and so does the VRAM kept for it
        back = X.undo_layout(cfg)
        self.assertEqual((back["images"], X.vision_mode(back)), ({"quant": "Q8_0"}, "video"))
        self.assertEqual(X.arg_of(back, "--vram-reserve-mib"), str(X.IMAGE_RESERVE_MIB))

    def test_tensor_drops_a_picture_reserve_left_without_pictures(self):
        miss, need = X.tp_missing, X.model_need
        X.tp_missing, X.model_need = (lambda cfg: []), (lambda m: {"resident": 20 * GiB})
        try:
            base = base_cfg(images=True)
            base.pop("images")                              # pictures turned off, their reserve left behind
            base["args"] += ["--pack", "/p/pack", "--mtp", "/p/pack/mtp-rt"]
            cfg = X.layout_cfg(base, "tensor", cards=[A, B])
        finally:
            X.tp_missing, X.model_need = miss, need
        self.assertEqual(X.arg_of(cfg, "--vram-reserve-mib"), "512")
        self.assertEqual(X.arg_of(X.undo_layout(cfg), "--vram-reserve-mib"), "512")   # not back with the undo

    def test_tensor_of_older_xeway_gives_its_pictures_back(self):
        # 1.1.2's tensor layout put the picture reader in its restore record: it is offered again and taken out of it
        v = {"mmproj": "/m/mmproj.gguf"}
        cfg = {"args": [], "xeway": {"layout_restore": {"keys": {"vision": v, "images": None},
                                                        "flags_removed": ["--vision"]}}}
        self.assertEqual(X.vision_section(cfg), v)
        self.assertEqual(X.vision_unstash(cfg), v)
        rs = cfg["xeway"]["layout_restore"]
        self.assertEqual((rs["keys"], rs["flags_removed"]), ({"images": None}, []))
        self.assertIsNone(X.vision_unstash(cfg))

    @staticmethod
    def features(has_cache, has_save=False):
        return {f for f, on in (("tensor-cache", has_cache), ("tensor-save", has_save)) if on}

    def tensor_cache_cfg(self, has_cache, cache_mib="4096", has_save=False):
        miss, need, has = X.tp_missing, X.model_need, X.release_has
        X.tp_missing, X.model_need = (lambda cfg: []), (lambda m: {"resident": 20 * GiB})
        X.release_has = lambda cfg, f: f in self.features(has_cache, has_save)
        try:
            base = base_cfg()
            base["args"] += ["--pack", "/p/pack", "--mtp", "/p/pack/mtp-rt", "--conversation-cache-mib", cache_mib,
                             "--conversation-cache-slots", "4", "--conversation-cache-min-tokens", "4096",
                             "--conversation-save-mib", "8192"]
            return X.layout_cfg(base, "tensor", cards=[A, B])
        finally:
            X.tp_missing, X.model_need, X.release_has = miss, need, has

    def test_tensor_keeps_the_conversation_cache(self):
        cfg = self.tensor_cache_cfg(True)
        a = X.arg_of
        self.assertEqual((a(cfg, "--conversation-cache-mib"), a(cfg, "--conversation-cache-slots"),
                          a(cfg, "--conversation-cache-min-tokens")), ("4096", "4", "4096"))
        self.assertIsNone(a(cfg, "--conversation-save"))     # not on disk yet
        self.assertIsNone(a(cfg, "--conversation-save-mib"))
        back = X.undo_layout(cfg)
        self.assertEqual((a(back, "--conversation-save"), a(back, "--conversation-cache-mib")),
                         ("/s/conv-save-x", "4096"))

    def test_tensor_cache_off_where_the_release_has_none(self):
        cfg = self.tensor_cache_cfg(False)
        self.assertEqual(X.arg_of(cfg, "--conversation-cache-mib"), "0")
        self.assertIsNone(X.arg_of(cfg, "--conversation-cache-slots"))

    def tensor_refresh(self, cfg, has_cache=True, has_save=False):
        import tempfile
        miss, need, has = X.tp_missing, X.model_need, X.release_has
        X.tp_missing, X.model_need = (lambda c: []), (lambda m: {"resident": 20 * GiB})
        X.release_has = lambda c, f: f in self.features(has_cache, has_save)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.json"
            path.write_text(json.dumps(cfg))
            try:
                said = []
                m = X.tensor_cache_refresh({"id": "x", "path": str(path), "cfg": cfg}, said.append)
                return m["cfg"], json.loads(path.read_text()), said
            finally:
                X.tp_missing, X.model_need, X.release_has = miss, need, has

    def test_tensor_cache_comes_back_with_the_release(self):
        old = self.tensor_cache_cfg(False)                   # laid out on a release without it
        now, disk, said = self.tensor_refresh(old)
        self.assertEqual((X.arg_of(now, "--conversation-cache-mib"), X.arg_of(disk, "--conversation-cache-mib")),
                         ("4096", "4096"))
        self.assertEqual(X.arg_of(now, "--conversation-cache-slots"), "4")
        self.assertEqual(len(said), 1)
        same, _, said = self.tensor_refresh(old, has_cache=False)   # still a release without it: unchanged
        self.assertEqual((X.arg_of(same, "--conversation-cache-mib"), said), ("0", []))

    def test_tensor_cache_off_by_choice_stays_off(self):
        off = self.tensor_cache_cfg(False, cache_mib="0")
        now, _, said = self.tensor_refresh(off)
        self.assertEqual((X.arg_of(now, "--conversation-cache-mib"), said), ("0", []))

    def test_tensor_keeps_its_saved_conversations(self):
        cfg = self.tensor_cache_cfg(True, has_save=True)
        self.assertEqual(X.arg_of(cfg, "--conversation-save"), "/s/conv-save-x-tensor")   # a folder of its own
        self.assertEqual(X.arg_of(cfg, "--conversation-save-mib"), "8192")
        self.assertEqual(X.arg_of(X.undo_layout(cfg), "--conversation-save"), "/s/conv-save-x")

    def test_tensor_saves_come_back_with_the_release(self):
        old = self.tensor_cache_cfg(True)                    # the cache, but a release without the files
        self.assertIsNone(X.arg_of(old, "--conversation-save"))
        now, disk, said = self.tensor_refresh(old, has_save=True)
        self.assertEqual((X.arg_of(now, "--conversation-save"), X.arg_of(disk, "--conversation-save")),
                         ("/s/conv-save-x-tensor", "/s/conv-save-x-tensor"))
        self.assertEqual(len(said), 1)
        same, _, said = self.tensor_refresh(now, has_save=True)   # nothing left to bring back
        self.assertEqual((X.arg_of(same, "--conversation-save"), said), ("/s/conv-save-x-tensor", []))

    def test_tensor_takes_whole_pairs(self):
        X._intel_cards = lambda: [(A, "/sys/a"), (B, "/sys/b"), (C, "/sys/c")]
        cfg = self.tensor_cfg()                              # every card: the one pair there is
        self.assertNotIn("replicas", cfg)
        self.assertEqual(X.cards_of(cfg), [A, B])
        with self.assertRaises(ValueError):
            self.tensor_cfg(cards=[A, B, C])                 # three cards named: not pairs

    def test_setup_offers_tensor_pairs(self):
        sys.path.insert(0, str(ROOT))
        from xeway_tui import model as M
        wz = M.Wizard.__new__(M.Wizard)
        wz.X, wz.cards, wz.snaps, wz.m, wz.host, wz.t = X, [(c, "B70") for c in (A, B, C, D)], [], None, {}, None
        wz.e = {"one_card": True, "arch": "qwen", "geometry": "qwen4_35b_a3b"}
        wz.f = {"card": A, "cards": None, "layout": "one", "gpus": 1, "split_at": None, "images": None}
        wz.need = lambda: None
        tp = {o["gpus"]: o for o in wz.card_options() if o.get("layout") == "tensor"}
        self.assertEqual(sorted(tp), [2, 4])                 # a pair, or two pairs; never three cards
        self.assertIn("2 pairs", tp[4]["label"])
        self.assertIn("untested", tp[4]["label"])
        wz.f.update(layout="tensor", gpus=4)
        self.assertEqual(wz.fit_gpus(), 2)                   # each pair holds the model

    def test_split_config_moves_to_other_cards(self):
        two = X.layout_cfg(base_cfg(), "split", split_at=20, cards=[A, B])
        three = X.split_cards_cfg(two, [A, B, C])
        self.assertEqual(X.arg_of(three, "--layer-split"), "16,32")      # a new even share for three
        self.assertEqual(X.arg_of(three, "--split-device"), f"{B},{C}")
        same = X.split_cards_cfg(two, [C, D])
        self.assertEqual((X.arg_of(same, "--layer-split"), same["gpu_pci"]), ("20", C))   # its own point kept

    def test_pick_cards_free_first(self):
        self.assertEqual(X.pick_cards(2, A, busy={B}), [A, C])
        self.assertEqual(X.pick_cards(3, None, busy={A}), [B, C, D])
        with self.assertRaises(ValueError):
            X.pick_cards(5)

    def test_host_for_some_cards(self):
        host = {"cards": 4, "vram": 96 * GiB, "card_vram": 24 * GiB, "vram_use": 90 * GiB, "ram": 64 * GiB,
                "ram_use": 56 * GiB}
        two = X.host_for(host, 2)
        self.assertEqual((two["cards"], two["vram"], two["vram_use"]), (2, 48 * GiB, 45 * GiB))
        self.assertIs(X.host_for(host, 4), host)
        self.assertTrue(X.split_host(host, 3)["split"])

    def test_quant_fit_uses_only_the_cards_it_needs(self):
        sys.path.insert(0, str(ROOT))
        from xeway_tui import model as M
        e = next(v for g in X.GROUPS for v in X.variants(g[0]) if v.get("arch") == "qwen")
        host = {"cards": 4, "card_vram": 24 * GiB, "vram": 96 * GiB, "vram_use": 90 * GiB, "ram": 64 * GiB,
                "ram_use": 56 * GiB}
        self.assertEqual(M.card_counts(X, e, 4), [1, 2, 3, 4])
        small = M.quant_fit(X, e, {"label": "s", "resident": 30 * GiB, "download": 0}, host)
        self.assertEqual((small["gpus"], small["short"]), (2, "2 cards"))     # all in VRAM on 2: 2 stay free
        mid = M.quant_fit(X, e, {"label": "m", "resident": 50 * GiB, "download": 0}, host)
        self.assertEqual((mid["gpus"], mid["short"]), (3, "3 cards"))
        big = M.quant_fit(X, e, {"label": "b", "resident": 110 * GiB, "download": 0}, host)
        self.assertEqual((big["gpus"], big["short"]), (4, "4 cards+RAM"))    # more than VRAM: every card, then RAM


class TensorFit(unittest.TestCase):
    """The tensor layout's fit (tp_fit): every expert half on GPU 0 beside the KV, the slots and the reserve.  The
    figures are Qwen4-35B-A3B Q8_0's halves on a 31.89 GiB B70 (2026-12-08: 262K x 2 with pictures refused, 128K x 2
    fit; 2026-12-09: 32K x 4 had 27.30 GiB free where the cache was sized)."""

    def setUp(self):
        import tempfile
        from unittest import mock
        self.tmp = tempfile.TemporaryDirectory()
        pack = Path(self.tmp.name, "pack-tp2-r0")
        pack.mkdir()
        rows = [f"{i} 8 8 {i * 427819008} 1671168 0 0 0" for i in range(40)]
        (pack / "native_experts.txt").write_text("# xestrata native experts xs1: ... (n_expert 256, total 0)\n"
                                                 + "\n".join(rows) + "\n")
        with open(pack / "dense.bin", "wb") as f:
            f.truncate(770196224)
        fam = {"kv_token": 11400.0, "seq_gib": 0.09, "max_ctx": 1048576}
        self.patches = [mock.patch.object(X, "tp_halves", lambda cfg: {"pack": [str(pack), str(pack)]}),
                        mock.patch.object(X, "family_of", lambda m: fam)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def cfg(self, ctx, reserve=None, par=2, prefill=None):
        a = ["--tp-device", "1", "--max-context", str(ctx)] + (["--vram-reserve-mib", str(reserve)] if reserve else [])
        return {"args": a + (["--prefill", str(prefill)] if prefill else []), "parallel": par}

    def test_experts_read_from_the_pack(self):
        self.assertEqual(X.tp_experts(X.tp_halves({})["pack"][0]), (10240, 1671168, 10240 * 1671168))

    def test_mixed_sizes_count_each_layers_own_with_a_ranking(self):
        # Flash-Next UD-IQ3_XXS: the largest expert times all of them was 7 GiB above what the engine holds
        pack = Path(X.tp_halves({})["pack"][0])
        (pack / "native_experts.txt").write_text("# x (n_expert 512, total 0)\n0 22 20 0 1331200 0 0 0\n"
                                                 "1 22 20 0 985600 0 0 0\n")
        self.assertEqual(X.tp_experts(str(pack)), (1024, 1331200, 512 * (1331200 + 985600)))
        cfg, card = self.cfg(131072), 31.89 * X.GiB
        uniform = X.tp_fit(cfg, card=card)["need"]
        ranking = pack / "profile.bin"
        ranking.write_bytes(b"STRP")
        cfg["args"] += ["--expert-profile", str(ranking)]
        self.assertEqual(uniform - X.tp_fit(cfg, card=card)["need"], 512 * (1331200 - 985600))

    def test_q8_with_pictures_refused_at_256k_fits_at_128k(self):
        card = 31.89 * X.GiB
        ft = X.tp_fit(self.cfg(262144, 5632, prefill=4096), card=card)   # the 12-08 config's chunk
        self.assertFalse(ft["fits"])
        self.assertEqual(ft["best"], 131072)
        self.assertTrue(X.tp_fit(self.cfg(131072, 5632, prefill=4096), card=card)["fits"])
        words = X.tp_fit_words({"id": "q8"}, ft, 262144, 2)
        self.assertIn("all 10240 expert halves", words)
        self.assertIn("xeway set q8 context 131072", words)

    def test_without_pictures_256k_fits(self):
        self.assertTrue(X.tp_fit(self.cfg(262144), card=31.89 * X.GiB)["fits"])

    def test_free_never_above_the_engines(self):
        # the engine's "expert cache auto: N GiB free" at the starts the formula was fitted to (Q8_0, int8 KV)
        for ctx, par, engine in ((262144, 2, 23.08), (131072, 2, 25.83), (32768, 4, 27.30)):
            free = X.tp_fit(self.cfg(ctx, par=par), card=31.89 * X.GiB)["free"] / X.GiB
            self.assertLessEqual(free, engine, (ctx, par))
            self.assertGreater(free, engine - 0.3, (ctx, par))

    def test_q8_200k_four_at_once_fits(self):
        # refused by the first form, which was 3 GiB low at four requests
        ft = X.tp_fit(self.cfg(204800, 512, par=4, prefill=4096), card=31.89 * X.GiB)
        self.assertTrue(ft["fits"])
        self.assertGreater(ft["free"] - ft["need"], 1.0 * X.GiB)

    def test_prompt_buffers_follow_the_chunk(self):
        self.assertAlmostEqual(X.tp_prompt(self.cfg(1, prefill=4096)) / 2 ** 20, 2880)
        self.assertAlmostEqual(X.tp_prompt(self.cfg(1, prefill=1024)) / 2 ** 20, 840)
        self.assertEqual(X.tp_prompt(self.cfg(1)), X.tp_prompt(self.cfg(1, prefill=2048)))
        self.assertEqual(X.tp_prompt({"args": ["--prefill", "auto"]}), X.tp_prompt(self.cfg(1, prefill=2048)))
        fn = {"xeway": {"layout_restore": {"base": "split"}}}                     # Flash-Next: the engine's own figures
        for chunk, mib in ((2048, 699), (4096, 1489)):
            got = X.tp_prompt({**fn, "args": ["--prefill", str(chunk)]}) / 2 ** 20
            self.assertTrue(mib <= got <= mib + 64, (chunk, got))
        self.assertGreater(X.tp_prompt({**fn, "args": ["--prefill", "8192"]}) / 2 ** 20, 5000)   # not measured

    def test_not_tensor_or_unpacked_cannot_tell(self):
        self.assertIsNone(X.tp_fit({"args": ["--max-context", "262144"]}, card=31.89 * X.GiB))
        Path(X.tp_halves({})["pack"][0], "native_experts.txt").unlink()
        self.assertIsNone(X.tp_fit(self.cfg(262144, 5632), card=31.89 * X.GiB))


class TpStartFailure(unittest.TestCase):
    """The tensor layout's start failures that send the model back to the layer split."""

    def failure(self, lines):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            log.write_text("\n".join(lines) + "\n")
            cfg = {**base_cfg(), "log": str(log)}
            cfg["args"] = cfg["args"] + ["--tp-device", B]
            return X.tp_start_failure(cfg)

    def test_room_for_the_halves(self):
        why = self.failure(["xestrata generate: tensor parallel, CUDA0: every expert of its half does not fit (x)"])
        self.assertIn("does not fit", why)

    def test_every_expert_resident(self):
        # 2026-12-08: the 262K start died on this line and the launcher left production down
        why = self.failure(["start", "xestrata generate: verify: tensor parallel needs every expert resident on both GPUs"])
        self.assertEqual(why, "needs every expert resident on both GPUs")

    def test_other_errors_are_not_layout_failures(self):
        self.assertIsNone(self.failure(["xestrata generate: out of memory", "tensor parallel exchanges in BF16"]))

    def test_split_layout_never_falls_back(self):
        self.assertIsNone(X.tp_start_failure(base_cfg()))
