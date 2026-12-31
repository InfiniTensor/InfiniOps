"""Check direct observations independently from the SDK's generated inventory."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_provider_coverage import coverage


class CoverageTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.log = self.root / "result"
        self.manifest = dict(device="cpu", generated=[], skipped={"math/sin": "missing"}, metadata={})
        (self.root / "math").mkdir()
        suite = dict(contract="sin", cases=[dict(name="ok"), dict(name="bad", expect_reject=True)])
        (self.root / "math/sin.json").write_text(json.dumps(suite))
        digest = hashlib.sha256(b'{"case":{"name":"ok"},"contract":"sin"}').hexdigest()
        self.rows = [dict(record="run_manifest", explicit_stream=True),
                     dict(case="sin/ok", case_hash=digest, entry="provider", provider="other",
                          device="cpu", status="pass"),
                     dict(record="run_summary", status="development_pass")]

    def result(self):
        self.log.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
        return coverage(self.manifest, self.root, [self.log])["mappings"]["math/sin"]

    def test_alternative_and_stale_case(self):
        self.assertTrue(self.result()["complete"])
        self.assertFalse(self.result()["emitted"])
        self.assertEqual(self.result()["positive_cases"], {"ok": ["other"]})
        for patch in (dict(entry="functional_default"), dict(case_hash="old"), dict(status="not_qualified")):
            original = self.rows[1].copy()
            self.rows[1].update(patch)
            self.assertFalse(self.result()["complete"])
            self.rows[1] = original

    def test_failed_or_partial_run(self):
        for i, key, value in [(1, "status", "fail"), (1, "device", "other"),
                              (0, "explicit_stream", False), (2, "status", "fail")]:
            orig = self.rows[i][key]
            self.rows[i][key] = value
            with self.assertRaises(ValueError):
                self.result()
            self.rows[i][key] = orig
        self.rows.pop()
        with self.assertRaises(ValueError):
            self.result()


if __name__ == "__main__":
    unittest.main()
