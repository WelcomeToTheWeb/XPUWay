"""A config follows the newest release of its shape at start, a newer engine too; it stays when the shape differs, the
config pins its release, the new engine dropped one of its options or it failed on that release before.  A start that
dies on a new engine goes back to the old release.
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

    def rel(self, name, engine=b"E1", geometry=None, flags=None):
        r = self.root / "release" / name
        (r / "engine/lib").mkdir(parents=True)
        if flags is not None:                # an engine whose --help names these options
            engine = ("#!/bin/sh\necho '" + " ".join(flags) + "'\n").encode()
        (r / "engine/xestrata-engine").write_bytes(engine)
        if flags is not None:
            os.chmod(r / "engine/xestrata-engine", 0o755)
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

    def cfg(self, r, args=None, **xp):
        c = {"exe": str(r / "engine/strata"), "vision": {"exe": str(r / "engine/xestrata-vision")}}
        if args:
            c["args"] = args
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

    def test_other_engine_moves_and_says_it_can_go_back(self):
        old = self.rel("r9", engine=b"OLD")
        new = self.rel("r15", engine=b"NEW")
        said = []
        m = X.follow_release(self.cfg(old), say=said.append)
        self.assertEqual(m["cfg"]["exe"], str(new / "engine/strata"))
        self.assertTrue(m["moved"]["engine"])
        self.assertEqual(m["moved"]["from"], "r9")
        self.assertIn("goes back to r9", said[-1])

    def test_same_engine_move_is_not_an_engine_change(self):
        old, _ = self.rel("r12"), self.rel("r13")
        m = X.follow_release(self.cfg(old), say=lambda s: None)
        self.assertFalse(m["moved"]["engine"])
        self.assertIsNone(X.release_back(m, 1, say=lambda s: None))     # nothing to go back from

    def test_a_failed_release_is_skipped_for_the_next_newest(self):
        old = self.rel("r9", engine=b"A")
        mid = self.rel("r14", engine=b"B")
        self.rel("r15", engine=b"C")
        why = []
        self.assertEqual(X.newer_release(self.cfg(old, release_skip={"r15": "exited"})["cfg"], why), mid)
        self.assertIn("r15", why[0])

    def test_a_dropped_option_keeps_it_off_that_release(self):
        old = self.rel("r9", flags=["--pack", "--old-knob"])
        mid = self.rel("r14", engine=b"x", flags=["--pack", "--old-knob", "--new"])
        self.rel("r15", flags=["--pack", "--new"])
        why = []
        c = self.cfg(old, args=["--pack", "/p", "--old-knob", "3", "--not-in-any-help"])["cfg"]
        self.assertEqual(X.newer_release(c, why), mid)
        self.assertIn("--old-knob", why[0])
        # an option no help lists (help is not complete) blocks nothing
        self.assertEqual(X.newer_release(self.cfg(old, args=["--not-in-any-help"])["cfg"]).name, "r15")

    def test_back_restores_the_config_and_remembers_the_release(self):
        old = self.rel("r9", engine=b"A")
        self.rel("r15", engine=b"B")
        X.STATE, state = self.root / "state", X.STATE
        try:
            m = X.follow_release(self.cfg(old), say=lambda s: None)
            (self.root / "state").mkdir()
            X.log_path(m["id"]).write_text("boom\n")
            said = []
            b = X.release_back(m, 134, say=said.append)
            on_disk = json.loads(m["path"].read_text())
            self.assertEqual(on_disk["exe"], str(old / "engine/strata"))
            self.assertIn("134", on_disk["xpuway"]["release_skip"]["r15"])
            self.assertEqual(b["cfg"]["exe"], str(old / "engine/strata"))
            self.assertNotIn("moved", b)
            self.assertIn("boom", (self.root / "state" / (X.log_path("m").name + ".r15.failed")).read_text())
            self.assertIsNone(X.newer_release(on_disk))                    # r15 is not tried again
            X.save_release_policy({"path": m["path"]}, pin=False)          # follow: forget it
            self.assertEqual(X.newer_release(json.loads(m["path"].read_text())).name, "r15")
        finally:
            X.STATE = state

    def test_start_goes_back_when_the_new_engine_dies(self):
        old = self.rel("r9", engine=b"A")
        self.rel("r15", engine=b"B")
        m0 = self.cfg(old)
        X.STATE, state = self.root / "state", X.STATE
        (self.root / "state").mkdir()
        launched = []

        class Proc:
            def __init__(self, code):
                self.returncode = code
            def poll(self):
                return self.returncode

        def fake_launch(m):
            launched.append(m["cfg"]["exe"])
            X.log_path(m["id"]).write_text("log\n")
            return Proc(1 if "/r15/" in m["cfg"]["exe"] else None)

        class Lock:
            def close(self):
                pass
        saved = {k: getattr(X, k) for k in ("launch", "start_plan", "_lock", "port_busy", "loaded", "router_settings",
                                            "serve_port", "cards_words", "serve_host", "behind_router")}
        try:
            X.launch = fake_launch
            X.start_plan = lambda m: {"error": None, "stop": [], "cards": []}
            X._lock = lambda: Lock()
            X.port_busy = lambda p: False
            X.loaded = lambda p: "/r9/" in launched[-1]
            X.router_settings = lambda: {"on": False}
            X.serve_port = lambda c: 1
            X.cards_words = lambda c: "no cards"
            X.serve_host = lambda c: "127.0.0.1"
            X.behind_router = lambda c: False
            said = []
            self.assertTrue(X.start(m0, say=said.append))
            self.assertEqual([Path(e).parent.parent.name for e in launched], ["r15", "r9"])
            self.assertIn("r15", json.loads(m0["path"].read_text())["xpuway"]["release_skip"])
            self.assertTrue(any("back on r9" in s for s in said))
        finally:
            for k, v in saved.items():
                setattr(X, k, v)
            X.STATE = state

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
