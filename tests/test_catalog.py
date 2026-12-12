"""xeway's catalog against a repository's file list, without the Hub or a GPU: the Qwen4-35B-A3B variants whose n-gram
table is shared (ISTA-DASLab keeps it once for every size, UkisAI's is Unsloth's own file).
Run: python3 -m unittest discover -s tests"""
import hashlib
import importlib.machinery
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.argv = ["xeway"]
_loader = importlib.machinery.SourceFileLoader("xeway_cli_catalog", str(ROOT / "xeway"))
_spec = importlib.util.spec_from_loader("xeway_cli_catalog", _loader)
assert _spec is not None
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)

TABLE = b"the n-gram table"
TABLE_SHA = hashlib.sha256(TABLE).hexdigest()


def rec(path: str, size: int = 10, oid: str = "") -> dict:
    return {"type": "file", "path": path, "size": size,
            "lfs": {"oid": oid or hashlib.sha256(path.encode()).hexdigest()}}


GSQ = "Qwen4-35B-A3B-GSQ-RCO-{}-00001-of-00002.gguf"
SWIFT = "{0}/Swift-Qwen4-35B-A3B-{0}-0000{1}-of-00002.gguf"
HUB = {
    "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF":
        [rec(GSQ.format(q)) for q in ("IQ2_S", "Q2_K_XL", "IQ3_XXS", "IQ3_S")] +
        [rec("ngram/Qwen4-35B-A3B-ngram-BF16.gguf", 40),
         rec("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", len(TABLE), TABLE_SHA),
         rec("mmproj-Qwen4-35B-A3B-BF16.gguf", 3)],
    "ukisai/Swift-Qwen4-35B-A3B-GGUF":
        [rec(SWIFT.format("Q4_K_XL", 1)), rec(SWIFT.format("Q4_K_XL", 2), len(TABLE), TABLE_SHA),
         rec(SWIFT.format("Q8_0", 1)),                                  # its second shard is not uploaded yet
         rec("Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S.gguf"), rec("mmproj-BF16.gguf", 3)],
}


class Qwen4Variants(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.models = Path(tmp.name) / "models"
        self.models.mkdir()
        for name, val in (("MODELS_DIR", self.models), ("PACKS_DIR", Path(tmp.name) / "packs"),
                          ("hf_files", lambda repo, refresh=False: HUB[repo]), ("models", list)):
            p = mock.patch.object(X, name, val)
            p.start()
            self.addCleanup(p.stop)
        self.gsq, self.swift = X.variant("qwen4-35b-gsq"), X.variant("qwen4-35b-swift")

    def size(self, e: dict, tier: str) -> dict:
        return next(t for t in X.hf_sizes(e) if t["tier"] == tier)

    def unsloth_table(self) -> Path:
        f = self.models / "unsloth-Qwen4-35B-A3B-Q8_0" / "Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf"
        f.parent.mkdir()
        f.write_bytes(TABLE)
        X.source_note(f.parent, f.name, TABLE_SHA)
        return f

    def test_the_shared_table_is_every_sizes_last_shard(self):
        t = self.size(self.gsq, "IQ3_S")
        self.assertEqual([(x["path"], x["name"]) for x in t["files"]],
                         [(GSQ.format("IQ3_S"), GSQ.format("IQ3_S")),
                          ("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf")])
        self.assertEqual((t["download"], t["resident"]), (10 + len(TABLE), 10))

    def test_the_size_the_engine_cannot_run_is_not_offered(self):
        self.assertEqual({t["tier"] for t in X.hf_sizes(self.gsq)}, {"IQ2_S", "IQ3_XXS", "IQ3_S"})

    def test_only_complete_sizes_with_their_table(self):
        self.assertEqual([t["tier"] for t in X.hf_sizes(self.swift)], ["Q4_K_XL"])

    def test_another_publishers_same_table_is_linked(self):
        f = self.unsloth_table()
        for e, tier in ((self.gsq, "IQ3_XXS"), (self.swift, "Q4_K_XL")):
            plan = X.fetch_plan(e, self.size(e, tier))
            self.assertEqual(list(plan["link"].values()), [f])
            self.assertEqual(plan["bytes"], 10 + 3)                    # the weights and the vision encoder

    def test_a_table_changed_since_its_record_is_not_linked(self):
        self.unsloth_table().write_bytes(b"another table!!!!")
        self.assertEqual(X.fetch_plan(self.gsq, self.size(self.gsq, "IQ3_S"))["link"], {})

    def test_a_linked_table_is_recorded(self):
        f = self.unsloth_table()
        t = self.size(self.gsq, "IQ3_S")
        plan = {"link": {t["files"][1]["name"]: f}, "get": [], "bytes": 0}
        with mock.patch.object(X, "fetch_plan", lambda e, t: plan), \
                mock.patch.object(X, "release_for", lambda e: None):
            X.fetch(self.gsq, t, say=lambda s: None)
        dst = t["dir"] / t["files"][1]["name"]
        self.assertTrue(dst.samefile(f))
        self.assertEqual(X.local_sha256(dst), TABLE_SHA)

    def test_an_installed_model_is_its_own_variant(self):
        for e, tier in ((self.gsq, "IQ3_S"), (self.swift, "Q4_K_XL")):
            t = self.size(e, tier)
            m = {"id": t["id"], "cfg": {"args": ["--native", str(t["dir"] / t["files"][0]["name"])]}}
            self.assertIs(X.family_of(m), e)
            self.assertEqual(X.quant_of(m), tier)


if __name__ == "__main__":
    unittest.main()
