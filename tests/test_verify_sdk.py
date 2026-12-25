import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import rt_provenance
import verify_sdk


class EvidenceTests(unittest.TestCase):
    def test_runner_coverage_uses_logical_cases_and_actual_default_results(self):
        required = {"case": "c/one", "case_hash": "a" * 64}
        records = [
            {"record": "run_manifest", "selected_contracts": 1, "selected_cases": 2,
             "required_selected": [required]},
            {"status": "pass", "entry": "functional_default", **required},
            {"status": "pass", "entry": "functional_default", "case": "c/two", "case_hash": "b" * 64},
        ]

        def output(rows):
            summary = {"record": "run_summary", "status": "development_pass",
                       "executed_invocations": 1, "expected_rejections": 1,
                       "selected_cases": 2, "unsupported_cases": 0}
            return "\n".join(json.dumps(r) for r in [*rows, summary])

        expected = {"c/one": ("cases", "a" * 64, "pass"),
                    "c/two": ("session_cases", "b" * 64, "expected_rejection")}
        self.assertTrue(verify_sdk.standalone_suite_executed("PASS public_suites=1 cases=1", expected))
        self.assertFalse(verify_sdk.standalone_suite_executed("PASS public_suites=1 cases=10", expected))

        def complete(rows):
            return verify_sdk.public_suite_executed(output(rows), expected)

        self.assertFalse(complete(records))
        records[-1]["status"] = "expected_rejection"
        self.assertTrue(complete(records))
        self.assertFalse(complete(records[:-1]))
        self.assertFalse(complete(records + [records[-1]]))
        self.assertFalse(complete(records + [{"status": "fail"}]))
        self.assertFalse(verify_sdk.public_suite_executed("PASS public_suites=1 cases=2", expected))
        records[-1]["case_hash"] = "c" * 64
        self.assertFalse(complete(records))

    def test_suite_expectations_include_rejections_and_session_cases(self):
        suite = Path(__file__).resolve().parents[1] / "suites/arithmetic/add.json"
        expected = verify_sdk.suite_expectations(suite)
        self.assertEqual(expected["infini.add@2:Tensor.Tensor.alpha.out/reject_dtype_mismatch"][2],
                         "expected_rejection")
        self.assertEqual(expected["infini.add@2:Tensor.Tensor.alpha.out/storage_uint8"][2], "pass")
        with self.assertRaisesRegex(ValueError, "duplicate suite case"):
            verify_sdk.suite_expectations(suite, suite)

    def args(self, root):
        return argparse.Namespace(
            work=root / "work",
            report=root / "report.json",
            rt_prefix=root / "missing-prefix",
            rt_source=root / "source",
            rt_source_manifest=root / "missing-lock.json",
            compiler="/usr/bin/g++",
            cmake="/usr/bin/cmake",
            ninja="/usr/bin/ninja",
        )

    def test_publish_exclusive(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "report.json"
            verify_sdk.publish_new(path, {"status": "passed"})
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                verify_sdk.publish_new(path, {"status": "failed"})
            self.assertEqual(path.read_bytes(), before)

    def test_existing_work_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            args = self.args(Path(temp))
            args.work.mkdir()
            with self.assertRaises(FileExistsError):
                verify_sdk.verify(args)
            self.assertFalse(args.report.exists())

    def test_existing_report_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            args = self.args(Path(temp))
            args.report.write_text("prior PASS")
            with self.assertRaises(FileExistsError):
                verify_sdk.verify(args)
            self.assertEqual(args.report.read_text(), "prior PASS")
            self.assertFalse(args.work.exists())

    def test_nested_report_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            args = self.args(Path(temp))
            args.report = args.work / "report.json"
            with self.assertRaises(ValueError):
                verify_sdk.verify(args)
            self.assertFalse(args.work.exists())

    def test_dot_segments_and_reports_inside_inputs_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            args = self.args(Path(temp))
            args.report = args.work / "unused" / ".." / "report.json"
            with self.assertRaises(ValueError):
                verify_sdk.verify(args)
            args = self.args(Path(temp))
            args.report = args.rt_source / "report.json"
            with self.assertRaises(ValueError):
                verify_sdk.verify(args)
            self.assertFalse(args.work.exists())

    def test_failure_retains_report_and_log(self):
        with tempfile.TemporaryDirectory() as temp:
            args = self.args(Path(temp))
            with self.assertRaises(FileNotFoundError):
                verify_sdk.verify(args)
            self.assertEqual(json.loads(args.report.read_text())["status"], "failed")
            self.assertTrue((args.work / "failure.log").is_file())
            before = args.report.read_bytes()
            with self.assertRaises(FileExistsError):
                verify_sdk.verify(args)
            self.assertEqual(args.report.read_bytes(), before)

    def test_installed_header_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "infini/rt").mkdir(parents=True)
            (root / "infini/rt.h").write_bytes(b"public")
            header = root / "infini/rt/tensor.h"
            header.write_bytes(b"fixed")
            expected = {
                "infini/rt.h": hashlib.sha256(b"public").hexdigest(),
                "infini/rt/tensor.h": hashlib.sha256(b"fixed").hexdigest(),
            }
            self.assertEqual(rt_provenance.compare_headers(expected, root), expected)
            header.write_bytes(b"foreign")
            with self.assertRaises(ValueError):
                rt_provenance.compare_headers(expected, root)

    def test_linux_shared_library_identity_path(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            (root / "lib").mkdir()
            (root / "lib/libinfinirt.so").write_bytes(b"identified-only")
            self.assertEqual(
                rt_provenance.binary_hashes(root),
                {"lib/libinfinirt.so": hashlib.sha256(b"identified-only").hexdigest()},
            )


if __name__ == "__main__":
    unittest.main()
