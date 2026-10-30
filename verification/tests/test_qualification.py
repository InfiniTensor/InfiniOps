import copy
import unittest

from conformance.qualification import GATES, fingerprint, qualify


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
