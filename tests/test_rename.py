"""xeway's one-time move from XPUWay's names (2026-12-07): the state folder, configs named xpuway-X, their files and
folders, the "xpuway" settings key, presets and the router's state; nothing while a server runs.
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
_loader = importlib.machinery.SourceFileLoader("xeway_cli_rename", str(ROOT / "xeway"))
_spec = importlib.util.spec_from_loader("xeway_cli_rename", _loader)
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)


class Rename(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        h = Path(self.tmp.name)
        self.old_state, self.state = h / ".local/state/xpuway", h / ".local/state/xeway"
        self.configs, self.presets = h / "XeWay/configs", h / "XeWay/presets"
        for d in (self.old_state, self.configs, self.presets):
            d.mkdir(parents=True)
        old = "xpuway-qwen4-q4"
        (self.configs / old).mkdir()
        (self.configs / old / "tokenizer").write_text("t")
        cfg = {"exe": "/r/release/xpuway-r16-qwen4/engine/strata", "cwd": str(self.configs / old),
               "model_name": old, "log": f"{h}/.local/state/xpuway/{old}.engine.log", "aliases": ["WebAI-Max"],
               "args": ["--expert-profile-save", f"{h}/.local/state/xpuway/expert-profile-{old}.bin"],
               "xpuway": {"port": 32123, "description": "settings from xpuway-qwen4-q4-2gpu"}}
        (self.configs / f"{old}.json").write_text(json.dumps(cfg))
        (self.configs / "other.json").write_text(json.dumps({"model_name": "other", "xpuway": {"port": 1}}))
        (self.old_state / f"expert-profile-{old}.bin").write_bytes(b"p")
        (self.old_state / f"{old}.engine.log").write_text("log")
        (self.presets / "p.json").write_text(json.dumps({"model": old}))
        self.patches = [mock.patch.object(X, k, v) for k, v in {
            "OLD_STATE": self.old_state, "STATE": self.state, "CONFIGS": self.configs, "PRESETS": self.presets,
            "ROUTER_FILE": self.state / "router.json", "SYSTEM_INSTALL": False}.items()]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def test_moves_everything_once(self):
        lines = []
        with mock.patch.object(X, "servers", return_value=[]), mock.patch.object(X, "pgrep", return_value=[]):
            self.assertTrue(X.migrate_old_name(say=lines.append))
            self.assertTrue(X.migrate_old_name(say=lines.append))   # the second time: nothing left
        self.assertFalse(self.old_state.exists())
        new = "xeway-qwen4-q4"
        cfg = json.loads((self.configs / f"{new}.json").read_text())
        self.assertFalse((self.configs / "xpuway-qwen4-q4.json").exists())
        self.assertEqual(cfg["model_name"], new)
        self.assertEqual(cfg["aliases"], ["WebAI-Max", "xpuway-qwen4-q4"])
        self.assertEqual(cfg["xeway"]["port"], 32123)
        self.assertNotIn("xpuway", cfg)
        self.assertEqual(cfg["exe"], "/r/release/xpuway-r16-qwen4/engine/strata")   # releases keep their names
        self.assertEqual(cfg["cwd"], str(self.configs / new))
        self.assertTrue((self.configs / new / "tokenizer").is_file())
        self.assertTrue(cfg["log"].endswith(f"/.local/state/xeway/{new}.engine.log"))
        self.assertTrue((self.state / f"expert-profile-{new}.bin").is_file())
        self.assertTrue((self.state / f"{new}.engine.log").is_file())
        self.assertIn(f"expert-profile-{new}.bin", cfg["args"][1])
        self.assertEqual(json.loads((self.presets / "p.json").read_text())["model"], new)
        self.assertEqual(json.loads((self.configs / "other.json").read_text())["xeway"], {"port": 1})
        self.assertEqual(sum("renamed" in x for x in lines), 1)

    def test_waits_while_a_server_runs(self):
        lines = []
        with mock.patch.object(X, "servers", return_value=[{"id": "x"}]), mock.patch.object(X, "pgrep", return_value=[]):
            self.assertFalse(X.migrate_old_name(say=lines.append))
        self.assertTrue(self.old_state.is_dir())
        self.assertTrue((self.configs / "xpuway-qwen4-q4.json").is_file())
        self.assertIn("once nothing runs", lines[0])


if __name__ == "__main__":
    unittest.main()
