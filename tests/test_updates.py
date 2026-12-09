"""xeway's model updates (xeway-source.json, check_size, update_size), without the Hub or a GPU: the Hub's file list,
its commit dates and the download are given.
Run: python3 -m unittest discover -s tests"""
import hashlib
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
sys.argv = ["xeway"]
_loader = importlib.machinery.SourceFileLoader("xeway_cli_updates", str(ROOT / "xeway"))
_spec = importlib.util.spec_from_loader("xeway_cli_updates", _loader)
assert _spec is not None
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class Updates(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.dir = root / "models" / "m-Q8_0"
        self.dir.mkdir(parents=True)
        self.packs = root / "packs"
        self.packs.mkdir()
        self.state = root / "state"
        self.state.mkdir()
        names = ("STATE", "UPDATES_FILE", "PACKS_DIR", "hub_files_of", "hf_last_commits", "models", "running", "fetch",
                 "hf_sizes", "tp_halves", "make_tp_halves", "undo_layout")
        self.keep = {k: getattr(X, k) for k in names}
        X.STATE, X.UPDATES_FILE, X.PACKS_DIR = self.state, self.state / "updates.json", self.packs
        self.hub = {}          # name -> (sha256, last commit ISO date)
        self.commits_asked = 0

        def hub_files_of(e, t):
            return [{"repo": "org/m", "path": f"Q8_0/{n}", "dst": self.dir / n, "size": 3, "sha256": h}
                    for n, (h, _d) in self.hub.items()]

        def hf_last_commits(repo, paths):
            self.commits_asked += 1
            return {p: {"date": self.hub[p.split("/")[-1]][1], "title": "Official MTP update"} for p in paths}
        X.hub_files_of, X.hf_last_commits = hub_files_of, hf_last_commits
        X.undo_layout = lambda cfg: cfg
        self.e = {"family": "fam", "repo": "org/m", "geometry": "qwen4_35b_a3b"}
        self.t = {"label": "Q8_0", "id": "m-q8-0", "config": "cfg-q8", "dir": self.dir, "pack": self.packs / "m-q8_0"}

    def tearDown(self):
        for k, v in self.keep.items():
            setattr(X, k, v)
        self.tmp.cleanup()

    def put(self, name: str, data: bytes, mtime: float | None = None) -> Path:
        f = self.dir / name
        f.write_bytes(data)
        if mtime is not None:
            os.utime(f, (mtime, mtime))
        return f

    # ---- the record
    def test_local_sha256_is_kept_and_taken_again_after_a_change(self):
        f = self.put("a.gguf", b"one")
        self.assertIsNone(X.local_sha256(f))                       # not hashed, not asked to
        self.assertEqual(X.local_sha256(f, hash_now=True), sha(b"one"))
        rec = json.loads((self.dir / X.SOURCE_FILE).read_text())
        self.assertEqual(rec["files"]["a.gguf"]["sha256"], sha(b"one"))
        self.assertEqual(X.local_sha256(f), sha(b"one"))            # from the record now
        f.write_bytes(b"two")
        os.utime(f, (time.time() + 5, time.time() + 5))
        self.assertIsNone(X.local_sha256(f))                       # changed since: the record no longer holds
        self.assertEqual(X.local_sha256(f, hash_now=True), sha(b"two"))

    # ---- the check
    def test_recorded_files_compare_by_sha256_even_at_the_same_size(self):
        self.put("a.gguf", b"old")
        X.source_note(self.dir, "a.gguf", sha(b"old"))
        self.hub = {"a.gguf": (sha(b"new"), "2026-12-07T14:04:00.000Z")}   # same 3 bytes, other content
        u = X.check_size(self.e, self.t)
        self.assertEqual(u["state"], "update")
        self.assertEqual(u["changed"][0]["name"], "a.gguf")
        self.assertEqual(u["changed"][0]["title"], "Official MTP update")
        self.assertIn("2026-12-07", X.update_words(u))
        self.hub = {"a.gguf": (sha(b"old"), "2026-12-01T00:00:00.000Z")}
        self.assertEqual(X.check_size(self.e, self.t)["state"], "current")

    def test_unhashed_files_are_judged_by_the_hubs_date(self):
        written = time.time() - 86400
        self.put("a.gguf", b"aaa", written)
        self.put("b.gguf", b"bbb", written)
        before = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(written - 3600))
        after = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(written + 3600))
        self.hub = {"a.gguf": (sha(b"zzz"), before), "b.gguf": (sha(b"yyy"), after)}
        u = X.check_size(self.e, self.t)
        self.assertEqual([c["name"] for c in u["changed"]], ["b.gguf"])      # changed on the Hub after the download
        self.assertEqual(u["changed"][0]["by"], "date")
        rec = json.loads((self.dir / X.SOURCE_FILE).read_text())
        self.assertEqual(rec["files"]["a.gguf"]["sha256"], sha(b"zzz"))      # current by date: the Hub's own recorded
        self.assertEqual(rec["files"]["a.gguf"]["by"], "date")
        self.assertNotIn("b.gguf", rec["files"])

    def test_no_date_means_unknown(self):
        self.put("a.gguf", b"aaa")
        self.hub = {"a.gguf": (sha(b"zzz"), "")}
        u = X.check_size(self.e, self.t)
        self.assertEqual((u["state"], u["unknown"]), ("unknown", ["a.gguf"]))

    def test_hash_now_settles_without_the_dates(self):
        self.put("a.gguf", b"aaa")
        self.hub = {"a.gguf": (sha(b"aaa"), "")}
        self.assertEqual(X.check_size(self.e, self.t, hash_now=True)["state"], "current")
        self.assertEqual(self.commits_asked, 0)

    # ---- the update
    def users(self, running=False):
        cfg = {"args": ["--native", str(self.dir / "a.gguf")]}
        X.models = lambda: [{"id": "cfg-q8", "cfg": cfg}]
        X.running = lambda i=None: {"id": i} if running else None

    def test_update_refuses_a_running_model_and_moves_nothing(self):
        self.put("a.gguf", b"old")
        X.source_note(self.dir, "a.gguf", sha(b"old"))
        self.hub = {"a.gguf": (sha(b"new"), "2026-12-07T14:04:00.000Z")}
        self.users(running=True)
        with self.assertRaises(ValueError):
            X.update_size(self.e, self.t, say=lambda *_: None)
        self.assertTrue((self.dir / "a.gguf").is_file())

    def test_update_moves_aside_what_changed_and_what_was_made_from_it(self):
        self.put("a.gguf", b"old")
        self.put("b.gguf", b"bbb")
        for n, b in (("a.gguf", b"old"), ("b.gguf", b"bbb")):
            X.source_note(self.dir, n, sha(b))
        self.hub = {"a.gguf": (sha(b"new"), "2026-12-07T14:04:00.000Z"),
                    "b.gguf": (sha(b"bbb"), "2026-12-01T00:00:00Z")}
        self.users()
        (self.packs / "m-q8_0").mkdir()
        halves = [self.dir / "tp2-r0", self.dir / "tp2-r1"]
        for h in halves:
            h.mkdir()
            (h / "a.gguf").write_bytes(b"half")
        hpacks = [self.packs / "m-q8_0-tp2-r0", self.packs / "m-q8_0-tp2-r1"]
        for p in hpacks:
            p.mkdir()
        X.tp_halves = lambda cfg: {"native": [str(h / "a.gguf") for h in halves], "pack": [str(p) for p in hpacks]}
        conv = self.state / "conv-save-cfg-q8-tensor"
        conv.mkdir()
        fetched, remade = [], []

        def fetch(e, t, say=print, progress=None):
            fetched.append(t["label"])
            self.put("a.gguf", b"new")
            return "cfg-q8"
        X.fetch, X.hf_sizes = fetch, lambda e, refresh=False: [self.t]
        X.make_tp_halves = lambda m, say=print, progress=None: remade.append(m["id"]) or True
        self.assertTrue(X.update_size(self.e, self.t, say=lambda *_: None))
        aside = next(self.dir.glob(".aside-*"))
        self.assertEqual((aside / "a.gguf").read_bytes(), b"old")              # the old file kept, not deleted
        self.assertTrue((aside / "tp2-r0").is_dir() and (aside / "tp2-r1").is_dir())
        self.assertEqual((self.dir / "b.gguf").read_bytes(), b"bbb")           # unchanged: left where it is
        self.assertFalse((self.packs / "m-q8_0").exists())
        self.assertTrue(all(not p.exists() for p in hpacks))
        self.assertFalse(conv.exists())
        self.assertTrue(any(self.state.glob("conv-save-cfg-q8-tensor.aside-*")))
        self.assertEqual((fetched, remade), (["Q8_0"], ["cfg-q8"]))

    def test_status_names_a_known_update(self):
        X.UPDATES_FILE.write_text(json.dumps({"checked": 1, "sizes": [
            {"family": "fam", "label": "Q8_0", "id": "m-q8-0", "config": "cfg-q8", "state": "update",
             "changed": [{"name": "a.gguf", "date": "2026-12-07T14:04:00Z", "title": "Official MTP update"}]}]}))
        self.assertEqual(X.update_of("cfg-q8")["label"], "Q8_0")
        self.assertIsNone(X.update_of("other"))
        line = "update: " + X.update_words(X.update_of("cfg-q8"))
        self.assertIn("a.gguf", line)
        self.assertIn('"Official MTP update"', line)


if __name__ == "__main__":
    unittest.main()
