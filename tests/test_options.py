"""xeway's engine options (the setup's Engine options step): what a config is offered and how a choice is written.
Run: python3 -m unittest discover -s tests"""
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

    def compilers(self, *installed):
        """Fake GPU compilers in the temporary folder: (version, ...) in the loader's order; XeWay's copies go there too."""
        root = Path(self.tmp.name)
        found = []
        for ver in installed:
            d = root / "sys" / ver
            d.mkdir(parents=True)
            for lib in ("libigc", "libigdfcl", "libiga64"):
                (d / f"{lib}.so.{ver}+0").write_text(ver)
                (d / f"{lib}.so.2").symlink_to(f"{lib}.so.{ver}+0")
            (d / "libopencl-clang2.so.22.1").write_text(ver)
            found.append((ver, d))
        for name, val in (("IGC_DIR", root / "igc"), ("IGC_CACHE", root / "cache"),
                          ("installed_compilers", lambda: list(found))):
            p = mock.patch.object(X, name, val)
            p.start()
            self.addCleanup(p.stop)
        return found

    def test_compiler_not_offered_with_one_installed(self):
        self.compilers("2.43.9")
        self.assertNotIn("gpu_compiler", {o["key"] for o in X.engine_options(self.model(["--native", "/m"])["cfg"])})

    def test_compiler_set_and_put_back(self):
        self.compilers("2.43.9", "2.41.16")
        m = self.model(["--native", "/m"], env={"KEEP": "1"})
        m["cfg"]["lib_dirs"] = ["/other"]
        self.path.write_text(json.dumps(m["cfg"]))
        before = json.loads(self.path.read_text())
        o = next(o for o in X.engine_options(m["cfg"]) if o["key"] == "gpu_compiler")
        self.assertEqual((o["values"], o["current"]), ([None, "2.41.16"], None))
        self.assertIn("2.43.9", X.option_words(o, None))
        X.save_options(m, {"gpu_compiler": "2.41.16"})
        cfg = json.loads(self.path.read_text())
        own = X.IGC_DIR / "2.41.16"
        self.assertEqual(cfg["lib_dirs"], [str(own), "/other"])        # before any other, or the system's is loaded
        self.assertTrue((own / "libopencl-clang2.so.22.1").is_file())
        self.assertEqual(X.igc_version(own), "2.41.16")
        self.assertEqual(cfg["env"], {"KEEP": "1", "SYCL_CACHE_DIR": str(X.IGC_CACHE / "2.41.16/sycl"),
                                      "NEO_CACHE_DIR": str(X.IGC_CACHE / "2.41.16/neo")})
        self.assertTrue(Path(cfg["env"]["NEO_CACHE_DIR"]).is_dir())
        self.assertEqual(X.preset_of(m)["options"]["gpu_compiler"], "2.41.16")
        X.save_options(m, {"gpu_compiler": None})
        after = json.loads(self.path.read_text())
        self.assertEqual({**after, "xeway": None}, {**before, "xeway": None})
        self.assertFalse(after.get("xeway"))

    def test_compiler_copy_outlives_the_package(self):
        found = self.compilers("2.43.9", "2.41.16")
        m = self.model(["--native", "/m"])
        X.save_options(m, {"gpu_compiler": "2.41.16"})
        del found[1]                                                   # the package removed
        self.assertIn("2.41.16", X.compilers()[1])

    def test_a_start_without_its_compiler_is_refused(self):
        self.compilers("2.43.9", "2.41.16")
        m = self.model(["--native", "/m"])
        X.save_options(m, {"gpu_compiler": "2.41.16"})
        rel = Path(self.tmp.name) / "rel"
        for f in (".venv/bin/python", "serve/server.py", "engine/strata"):
            (rel / f).parent.mkdir(parents=True, exist_ok=True)
            (rel / f).touch()
        m["cfg"]["exe"] = str(rel / "engine/strata")
        with mock.patch.object(X, "release_of", lambda cfg: rel):
            self.assertIsNone(X.launch_gap(m))
            (X.IGC_DIR / "2.41.16/libigc.so.2").unlink()
            self.assertIn("compiler default", X.launch_gap(m) or "")

    def test_preset_keeps_the_options(self):
        m = self.model(["--native", "/m", "--prefill", "2048"], par=1)
        self.assertEqual(X.preset_of(m)["options"]["prefill"], "2048")
        self.assertIn("options", X.PRESET_KEYS)


if __name__ == "__main__":
    unittest.main()
