"""Generated package audits run offline and leave every source artifact intact."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from aten_marlin_pack.generate import generate
from aten_pack.qualify import checksum
from check_generated_packages import audit, main


class GeneratedPackageAudit(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name) / "generated"
        generate(self.root, {"device": "cpu", "torch": "fixture"})
        self.manifest = self.root / "manifest.json"
        self.contract = next((self.root / "contracts").rglob("*.json"))
        self.suite = next((self.root / "suites").rglob("*.json"))

    def test_package_is_read_only(self):
        before = checksum(self.root)
        result = audit([self.root])
        self.assertEqual(before, checksum(self.root))
        self.assertEqual(result["contracts"], 1)
        self.assertEqual(result["with_findings"], 0)
        row, = result["packages"][0]["checks"]
        self.assertEqual(row["slots"]["order"], {"access": "read", "types": ["int32"]})
        self.assertEqual(row["slots"]["out"]["access"], "write")
        self.assertEqual(row["unobserved_storage"], [])

    def test_duplicate_case_name_changes_do_not_count_as_distinct_inputs(self):
        doc = json.loads(self.suite.read_text())
        positive = next(case for case in doc["cases"] if "expect_reject" not in case)
        reject = next(case for case in doc["cases"] if case.get("expect_reject") == "contract")
        doc["cases"] = [positive, dict(positive, name="renamed")]
        self.suite.write_text(json.dumps(doc))
        result = audit([self.root])
        self.assertEqual(result["with_findings"], 1)
        notes = result["packages"][0]["checks"][0]["findings"]
        self.assertTrue(any("mandatory contract rejection" in note for note in notes))
        doc["cases"].append(reject)
        self.suite.write_text(json.dumps(doc))
        report = self.root.parent / "audit.json"
        self.assertEqual(main([str(self.root), "--output", str(report)]), 1)
        row, = json.loads(report.read_text())["packages"][0]["checks"]
        self.assertTrue(any("distinct authored" in note for note in row["findings"]))

    def test_unused_integer_storage_is_not_an_execution_failure(self):
        spec = json.loads(self.contract.read_text())
        spec["dtypes"].append("int64")
        self.contract.write_text(json.dumps(spec))
        result = audit([self.root])
        self.assertEqual(result["with_findings"], 1)
        row, = result["packages"][0]["checks"]
        self.assertEqual(row["unobserved_storage"], ["int64"])
        self.assertEqual(row["slots"]["order"]["types"], ["int32"])

    def test_reject_incomplete_package(self):
        self.suite.rename(self.suite.with_suffix(".bak"))
        with self.assertRaisesRegex(ValueError, "same-path"):
            audit([self.root])

    def test_reject_obsolete_registration(self):
        (self.root / "providers" / "old.cc").write_text("INFINIOPS_REGISTER_OPERATOR(Old)\n")
        with self.assertRaisesRegex(ValueError, "obsolete provider"):
            audit([self.root])

    def test_reject_duplicate_builtin(self):
        source = Path(__file__).resolve().parents[1]
        path = next((source / "contracts").rglob("*.json")).relative_to(source / "contracts")
        for group in ("contracts", "suites"):
            target = self.root / group / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((source / group / path).read_bytes())
        manifest = json.loads(self.manifest.read_text())
        manifest["generated"] = [self.contract.stem, path.stem]
        self.manifest.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "duplicate catalog identity"):
            audit([self.root])

    def test_reject_stale_manifest(self):
        manifest = json.loads(self.manifest.read_text())
        manifest["generated"] = ["orphan"]
        self.manifest.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "manifest differs"):
            audit([self.root])

    def test_reject_mixed_sdks_and_duplicate_anchors(self):
        other = self.root.parent / "other"
        generate(other, {"device": "cpu", "torch": "fixture2"})
        with self.assertRaisesRegex(ValueError, "conflicting torch"):
            audit([self.root, other])
        with self.assertRaisesRegex(ValueError, "duplicate registration"):
            audit([self.root, self.root])

    def test_unavailable_package_does_not_create_coverage(self):
        empty = self.root.parent / "empty"
        empty.mkdir()
        (empty / "manifest.json").write_text(json.dumps({
            "device": "cpu", "torch": "fixture", "generated": {}, "unavailable": {"op": "absent"}
        }))
        result = audit([empty])
        self.assertEqual(result["contracts"], 0)
        self.assertEqual(result["packages"][0]["checks"], [])

    def test_leaf_registrations_keep_their_own_source_identities(self):
        for suffix in ("one", "two"):
            (self.root / "providers" / (suffix + ".cc")).write_text(
                f"INFINIOPS_IMPLEMENTATION(VARIANT, {suffix})\n")
        result = audit([self.root])
        self.assertEqual(len(result["packages"][0]["anchors"]), 3)

    def test_rule_header_must_be_available(self):
        doc = json.loads(self.contract.read_text())
        (self.root / "include" / doc["rule"]["header"]).unlink()
        with self.assertRaisesRegex(ValueError, "missing rule header"):
            audit([self.root])


if __name__ == "__main__":
    unittest.main()
