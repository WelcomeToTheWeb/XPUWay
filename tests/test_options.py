"""xeway's engine options (the setup's Engine options step): what a config is offered and how a choice is written.
Run: python3 -m unittest discover -s tests"""
import importlib.machinery
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.argv = ["xeway"]
_loader = importlib.machinery.SourceFileLoader("xeway_cli_options", str(ROOT / "xeway"))
_spec = importlib.util.spec_from_loader("xeway_cli_options", _loader)
assert _spec is not None
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)


class Options(unittest.TestCase):
    def setUp(self):
        self.keep = X.release_flags
        X.release_flags = lambda rel: None                 # the release cannot say: every option where it applies
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "m.json"

    def tearDown(self):
        X.release_flags = self.keep
        self.tmp.cleanup()

    def model(self, args, par=2, env=None):
        cfg = {"exe": "/r/engine/strata", "parallel": par, "args": args, "env": env or {}}
        self.path.write_text(json.dumps(cfg))
        return {"id": "m", "path": str(self.path), "cfg": cfg}

    def test_every_option_states_its_accuracy(self):
        for o in X.ENGINE_OPTIONS:
            self.assertIn(o["accuracy"], X.ACCURACY, o["key"])
            self.assertTrue(o["about"].endswith("."), o["key"])
        self.assertEqual(set(X.KV_ACCURACY), set(X.KV_TYPES))
        self.assertEqual(set(X.KV_LABEL), set(X.KV_TYPES))
        self.assertEqual(X.KV_ACCURACY["fp16"], "exact")
        self.assertEqual(X.KV_ACCURACY["q4_0"], "lossy")

    def test_offered_where_it_applies(self):
        full = {o["key"] for o in X.engine_options(self.model(
            ["--native", "/m/a.gguf", "--mtp", "/p/mtp", "--spec", "4", "--mmap-experts"])["cfg"])}
        self.assertTrue({"spec", "suffix_draft", "prefill", "decode_share", "adapt_async", "aux_cpus"} <= full)
        bare = {o["key"] for o in X.engine_options(self.model(["--pack", "/p"], par=1)["cfg"])}
        self.assertFalse(bare & {"spec", "suffix_draft", "prefill", "decode_share", "adapt_async"})
        self.assertIn("aux_cpus", bare)

    def test_a_value_outside_the_list_is_shown(self):
        o = next(o for o in X.engine_options(self.model(["--native", "/m", "--prefill", "3072"])["cfg"])
                 if o["key"] == "prefill")
        self.assertEqual(o["current"], "3072")
        self.assertIn("3072", o["values"])

    def test_save_writes_flags_switches_and_env(self):
        m = self.model(["--native", "/m", "--prefill", "4096", "--aux-cpus", "auto"],
                       env={"STRATA_BATCH_DECODE_SHARE": "0.5"})
        X.save_options(m, {"prefill": "8192", "aux_cpus": None, "cache_spread": True, "decode_share": "0.25",
                           "not_an_option": "x"})
        cfg = json.loads(self.path.read_text())
        self.assertEqual(X.arg_of(cfg, "--prefill"), "8192")
        self.assertNotIn("--aux-cpus", cfg["args"])                 # the engine's default: the flag left out
        self.assertIn("--prompt-cache-spread", cfg["args"])
        self.assertEqual(cfg["env"], {"XESTRATA_BATCH_DECODE_SHARE": "0.25"})     # the old name gone
        X.save_options(m, {"cache_spread": False, "decode_share": None})
        cfg = json.loads(self.path.read_text())
        self.assertNotIn("--prompt-cache-spread", cfg["args"])
        self.assertEqual(cfg["env"], {})

    def test_a_value_not_offered_is_refused(self):
        m = self.model(["--native", "/m"])
        with self.assertRaises(ValueError):
            X.save_options(m, {"prefill": "999"})

    def test_preset_keeps_the_options(self):
        m = self.model(["--native", "/m", "--prefill", "2048"], par=1)
        self.assertEqual(X.preset_of(m)["options"]["prefill"], "2048")
        self.assertIn("options", X.PRESET_KEYS)


if __name__ == "__main__":
    unittest.main()
