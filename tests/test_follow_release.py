"""A config follows a newer release at start when the engine is byte for byte the same (only the server and the web page
change), and stays when the engine differs, the shape differs or the config pins its release.
Run: python3 -m unittest discover -s tests"""
import importlib.machinery
import importlib.util
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.argv = ["xpuway"]
_loader = importlib.machinery.SourceFileLoader("xpuway_cli", str(ROOT / "xpuway"))
_spec = importlib.util.spec_from_loader("xpuway_cli", _loader)
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)


class FollowRelease(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self._here = X.HERE
        X.HERE = self.root
        self.t = time.time() - 1000

    def tearDown(self):
        X.HERE = self._here
        self.tmp.cleanup()

    def rel(self, name, engine=b"E1", geometry=None):
        r = self.root / "release" / name
        (r / "engine/lib").mkdir(parents=True)
        (r / "engine/xestrata-engine").write_bytes(engine)
        (r / "engine/lib/libx.so").write_bytes(b"L")
        os.symlink("xestrata-engine", r / "engine/strata")
        (r / "serve").mkdir()
        (r / "serve/server.py").write_text("")
        (r / ".venv/bin").mkdir(parents=True)
        (r / ".venv/bin/python").write_text("")
        (r / "BUILDINFO").write_text(f"release: {name}\n" + (f"geometry: {geometry}\n" if geometry else ""))
        self.t += 10
        os.utime(r / "BUILDINFO", (self.t, self.t))
        return r

    def cfg(self, r, **xp):
        c = {"exe": str(r / "engine/strata"), "vision": {"exe": str(r / "engine/xestrata-vision")}}
        if xp:
            c["xpuway"] = xp
        p = self.root / "configs" / "m.json"
        p.parent.mkdir(exist_ok=True)
        p.write_text(json.dumps(c))
        return {"id": "m", "path": p, "cfg": c}

    def test_same_engine_moves_and_keeps_a_backup(self):
        old, new = self.rel("r12"), self.rel("r13")
        m = X.follow_release(self.cfg(old), say=lambda s: None)
        self.assertEqual(m["cfg"]["exe"], str(new / "engine/strata"))
        self.assertEqual(m["cfg"]["vision"]["exe"], str(new / "engine/xestrata-vision"))
        self.assertEqual(json.loads(m["path"].read_text())["exe"], str(new / "engine/strata"))
        self.assertIn(str(old), (m["path"].parent / "m.json.bak-r12").read_text())

    def test_newest_matching_wins(self):
        old = self.rel("r10")
        self.rel("r11")
        newest = self.rel("r13")
        self.assertEqual(X.newer_release(self.cfg(old)["cfg"]), newest)

    def test_other_engine_stays(self):
        old = self.rel("glmtest", engine=b"GLM")
        self.rel("r13")
        self.assertIsNone(X.newer_release(self.cfg(old)["cfg"]))

    def test_other_shape_stays(self):
        old = self.rel("r12-qwen4", geometry="qwen4_35b_a3b")
        self.rel("r13")                      # Flash-Next shape, same bytes in this fake
        self.assertIsNone(X.newer_release(self.cfg(old)["cfg"]))
        new = self.rel("r13-qwen4", geometry="qwen4_35b_a3b")
        self.assertEqual(X.newer_release(self.cfg(old)["cfg"]), new)

    def test_pin_stays(self):
        old = self.rel("r10")
        self.rel("r13")
        self.assertIsNone(X.newer_release(self.cfg(old, release_pin=True)["cfg"]))

    def test_older_release_is_never_taken(self):
        self.rel("r10")
        new = self.rel("r13")
        self.assertIsNone(X.newer_release(self.cfg(new)["cfg"]))

    def test_gone_release_moves_to_newest_of_its_shape(self):
        # a deb/rpm upgrade replaced xpuway-1.0.3-qwen4 by 1.0.4's: the config follows, its engine differs or not
        old = self.root / "release" / "xpuway-1.0.3-qwen4"
        self.rel("xpuway-1.0.4", engine=b"F")
        q = self.rel("xpuway-1.0.4-qwen4", engine=b"Q", geometry="qwen4_35b_a3b")
        said = []
        m = X.follow_release(self.cfg(old), say=said.append)
        self.assertEqual(m["cfg"]["exe"], str(q / "engine/strata"))
        self.assertIn("no longer installed", said[0])
        self.assertIsNone(X.newer_release(self.cfg(old, release_pin=True)["cfg"]))
        f = self.root / "release" / "xpuway-1.0.3"
        self.assertEqual(X.newer_release(self.cfg(f)["cfg"]), self.root / "release" / "xpuway-1.0.4")


if __name__ == "__main__":
    unittest.main()
