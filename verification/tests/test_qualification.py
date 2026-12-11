import copy
from pathlib import Path
import tempfile
import unittest

from conformance.io import write_json
from conformance.qualification import GATES, IDENTITY_FIELDS, fingerprint, qualify
from conformance.sources import sha256_file


class QualificationTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {
            "schema_version": 1,
            "source_stack_fingerprint": "a" * 64,
            "baseline_artifact_sha256": "b" * 64,
            "candidate_artifact_sha256": "c" * 64,
            "required_cases": {g: ["required"] for g in GATES},
        }
        self.evidence = {
            k: v for k, v in self.manifest.items() if k != "required_cases"
        }
        self.evidence.update(
            manifest_fingerprint=fingerprint(self.manifest), results=[]
        )

    def test_zero_or_missing_cases_never_pass(self):
        self.assertEqual(
            qualify(self.manifest, self.evidence, fingerprint(self.manifest))["status"],
            "INCOMPLETE",
        )
        self.manifest["required_cases"]["performance"] = []
        self.evidence["manifest_fingerprint"] = fingerprint(self.manifest)
        with self.assertRaises(ValueError):
            qualify(self.manifest, self.evidence, fingerprint(self.manifest))

    def test_all_records_required_and_failure_not_offset(self):
        self.evidence["results"] = [
            {"gate": g, "case": "required", "status": "PASS", "report_sha256": "d" * 64}
            for g in GATES
        ]
        self.assertEqual(
            qualify(self.manifest, self.evidence, fingerprint(self.manifest))["status"],
            "RECORDS_COMPLETE",
        )
        self.evidence["results"][0]["status"] = "FAIL"
        self.assertEqual(
            qualify(self.manifest, self.evidence, fingerprint(self.manifest))["status"],
            "FAIL",
        )

    def test_wrong_artifact_duplicate_and_unknown_rejected(self):
        changed = copy.deepcopy(self.evidence)
        changed["candidate_artifact_sha256"] = "b" * 64
        with self.assertRaises(ValueError):
            qualify(self.manifest, changed, fingerprint(self.manifest))
        row = {"gate": GATES[0], "case": "required", "status": "NOT_RUN"}
        self.evidence["results"] = [row, row]
        with self.assertRaises(ValueError):
            qualify(self.manifest, self.evidence, fingerprint(self.manifest))
        self.evidence["results"] = [
            {"gate": "invented", "case": "required", "status": "PASS"}
        ]
        with self.assertRaises(ValueError):
            qualify(self.manifest, self.evidence, fingerprint(self.manifest))

    def test_summary_cannot_approve_modified_manifest_or_qualify_sdk(self):
        approved = fingerprint(self.manifest)
        self.manifest["required_cases"]["performance"].append("slow")
        self.evidence["manifest_fingerprint"] = fingerprint(self.manifest)
        with self.assertRaises(ValueError):
            qualify(self.manifest, self.evidence, approved)
        self.evidence["results"] = [
            {"gate": g, "case": c, "status": "PASS", "report_sha256": "d" * 64}
            for g, cases in self.manifest["required_cases"].items()
            for c in cases
        ]
        result = qualify(self.manifest, self.evidence, fingerprint(self.manifest))
        self.assertEqual(result["status"], "RECORDS_COMPLETE")
        self.assertFalse(result["sdk_qualified"])

    def write_case_report(self, root, gate, *, status="PASS", **overrides):
        raw = root / "result.json"
        if not raw.exists():
            write_json(raw, {"observation": "fixed fixture"})
        identity = {key: self.manifest[key] for key in IDENTITY_FIELDS}
        report = {
            **identity,
            "manifest_fingerprint": self.evidence["manifest_fingerprint"],
            "gate": gate, "case": "required", "status": status,
            "input_reports": [{"path": raw.name, "sha256": sha256_file(raw)}],
            **overrides,
        }
        receipt = root / f"{gate}.json"
        write_json(receipt, report)
        self.evidence["results"].append({
            "gate": gate, "case": "required", "status": status,
            "report_path": receipt.name, "report_sha256": sha256_file(receipt),
        })

    def test_report_readback_checks_each_case_with_shared_raw_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for gate in GATES:
                self.write_case_report(root, gate)
            result = qualify(
                self.manifest, self.evidence, fingerprint(self.manifest), reports_root=root
            )
        self.assertEqual(result["status"], "RECORDS_COMPLETE")
        self.assertEqual(result["verified_case_reports"], len(GATES))
        self.assertFalse(result["sdk_qualified"])

    def test_case_report_binding_must_match_even_with_valid_digest(self):
        for field, wrong_value in (
            ("candidate_artifact_sha256", "b" * 64),
            ("manifest_fingerprint", "e" * 64),
            ("case", "different-case"),
        ):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self.evidence["results"].clear()
                self.write_case_report(root, GATES[0], **{field: wrong_value})
                with self.assertRaisesRegex(ValueError, "Case report binding mismatch"):
                    qualify(self.manifest, self.evidence, fingerprint(self.manifest), reports_root=root)

    def test_report_and_referenced_bytes_must_be_present_and_match(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_case_report(root, GATES[0])
            row = self.evidence["results"][0]
            expected = fingerprint(self.manifest)
            raw = root / "result.json"
            raw.write_text("changed input report", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "mismatched input report"):
                qualify(self.manifest, self.evidence, expected, reports_root=root)
            raw.unlink()
            with self.assertRaisesRegex(ValueError, "Missing qualification report"):
                qualify(self.manifest, self.evidence, expected, reports_root=root)
            (root / row["report_path"]).write_text("changed case report", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Case report hash mismatch"):
                qualify(self.manifest, self.evidence, expected, reports_root=root)
            row["report_path"] = "../case.json"
            with self.assertRaisesRegex(ValueError, "Unsafe relative path"):
                qualify(self.manifest, self.evidence, expected, reports_root=root)

    def test_failed_report_is_verified_and_not_run_is_incomplete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_case_report(root, GATES[0], status="FAIL")
            self.evidence["results"].append({
                "gate": GATES[1], "case": "required", "status": "NOT_RUN",
            })
            expected = fingerprint(self.manifest)
            result = qualify(self.manifest, self.evidence, expected, reports_root=root)
            self.assertEqual(result["status"], "FAIL")
            self.assertEqual(result["verified_case_reports"], 1)
            self.assertEqual(result["failed"], [{"gate": GATES[0], "case": "required"}])
            self.assertIn({"gate": GATES[1], "case": "required"}, result["incomplete"])
            self.evidence["results"][0]["status"] = "PASS"
            with self.assertRaisesRegex(ValueError, "Case report binding mismatch"):
                qualify(self.manifest, self.evidence, expected, reports_root=root)
