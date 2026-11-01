"""A recorded CCL failure cannot hide earlier RT/Ops failures or input drift."""

import copy
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "complete_baseline_sdk", ROOT / "tools/complete_baseline_sdk.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class CompletionTests(unittest.TestCase):
    def fixture(self):
        report = {
            "status": "FAILED",
            "output_root": "/isolated/output",
            "errors": ["BuildError: Command failed: InfiniCCL-build"],
            "results": [
                {"id": name + "-" + phase, "returncode": 0}
                for name in ("InfiniRT", "InfiniOps")
                for phase in ("configure", "build", "install")
            ],
            "source_after": {"status": "verified"},
            "artifacts_before": {"status": "verified", "manifest_sha256": "a" * 64},
            "artifacts_after": {"status": "verified", "manifest_sha256": "a" * 64},
        }
        return report, {"output_root": "/isolated/output"}

    def test_matching_record_is_eligible_but_not_claimed_built(self):
        report, config = self.fixture()
        MODULE.validate_previous(report, config)
        self.assertEqual(report["status"], "FAILED")

    def test_earlier_failure_missing_install_and_wrong_failure_are_rejected(self):
        original, config = self.fixture()
        variants = []
        changed = copy.deepcopy(original)
        changed["results"][0]["returncode"] = 1
        variants.append(changed)
        changed = copy.deepcopy(original)
        changed["results"].pop()
        variants.append(changed)
        changed = copy.deepcopy(original)
        changed["errors"] = ["Input corruption"]
        variants.append(changed)
        for report in variants:
            with self.subTest(report=report), self.assertRaises(ValueError):
                MODULE.validate_previous(report, config)

    def test_output_mismatch_and_integrity_drift_are_rejected(self):
        original, config = self.fixture()
        for key, value in (
            ("output_root", "/other/output"),
            ("source_after", {"status": "mismatch"}),
            ("artifacts_after", {"status": "verified", "manifest_sha256": "b" * 64}),
        ):
            report = copy.deepcopy(original)
            report[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                MODULE.validate_previous(report, config)


if __name__ == "__main__":
    unittest.main()
