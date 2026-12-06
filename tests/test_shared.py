"""xpuway's shared-pass setting (a layer split's), without a GPU.
Run: python3 -m unittest discover -s tests"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_layouts import X, A, B, base_cfg   # noqa: E402


class SharedPass(unittest.TestCase):
    def setUp(self):
        self.keep = X._intel_cards, X.model_layers, X.release_has
        X._intel_cards = lambda: [(A, "/sys/a"), (B, "/sys/b")]
        X.model_layers = lambda cfg: 40
        X.release_has = lambda cfg, f: True

    def tearDown(self):
        X._intel_cards, X.model_layers, X.release_has = self.keep

    def split(self):
        cfg = X.layout_cfg(base_cfg(), "split", split_at=20)
        X.set_arg(cfg, "--batch-groups", "1")
        X.set_arg(cfg, "--prefill", "4096")
        cfg["env"]["STRATA_PREFILL_MMQ"] = "0"
        return cfg

    def test_on_then_off_restores(self):
        cfg = self.split()
        on = X.shared_cfg(cfg, True)
        self.assertTrue(X.shared_on(on))
        self.assertEqual(on["env"]["STRATA_SHARE"], "1")
        self.assertEqual(on["env"]["STRATA_PREFILL_MMQ"], "1")
        self.assertIsNone(X.arg_of(on, "--batch-groups"))
        self.assertEqual(X.arg_of(on, "--prefill"), "2048")
        self.assertEqual(X.arg_of(on, "--aux-cpus"), "auto")
        self.assertIn("--no-prefill-borrow", on["args"])
        self.assertEqual(X.shared_cfg(on, True), on)                  # on twice: no change
        off = X.shared_cfg(on, False)
        self.assertFalse(X.shared_on(off))
        self.assertEqual(off["env"], cfg["env"])
        for flag in ("--batch-groups", "--prefill", "--aux-cpus"):
            self.assertEqual(X.arg_of(off, flag), X.arg_of(cfg, flag))
        self.assertNotIn("--no-prefill-borrow", off["args"])

    def test_refused_on_one_card_or_old_release(self):
        with self.assertRaises(ValueError):
            X.shared_cfg(base_cfg(), True)
        X.release_has = lambda cfg, f: False
        with self.assertRaises(ValueError):
            X.shared_cfg(self.split(), True)

    def test_layout_change_turns_it_off(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.json"
            p.write_text(json.dumps(X.shared_cfg(self.split(), True)))
            m = {"id": "x", "path": p, "cfg": json.loads(p.read_text())}
            X.set_layout(m, "replicas")
            cfg = json.loads(p.read_text())
            self.assertFalse(X.shared_on(cfg))
            self.assertNotIn("STRATA_SHARE", cfg.get("env", {}))
            self.assertEqual(X.layout_of(cfg)["layout"], "replicas")

    def test_preset_keeps_it(self):
        m = {"id": "x", "path": Path("/nonexistent"), "cfg": X.shared_cfg(self.split(), True)}
        self.assertTrue(X.preset_of(m).get("shared"))
        self.assertIn("shared", X.PRESET_KEYS)


if __name__ == "__main__":
    unittest.main()
