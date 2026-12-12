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
        selected=[{'case':'c/one','case_hash':'a'*64},{'case':'c/two','case_hash':'b'*64}]
        records=[{'record':'run_manifest','selected_contracts':1,'selected_cases':2,'required_selected':selected}]
        records += [{'status':'pass','entry':'functional_default',**r} for r in selected]
        def output(rows):
            summary = {"record": "run_summary", "status": "development_pass",
                       "executed_invocations": len(rows)-1, "selected_cases": 2, "unsupported_cases": 0}
            return '\n'.join(json.dumps(r) for r in [*rows, summary])+'\nDEVELOPMENT_PASS device=cpu cases=4\n'
        self.assertTrue(verify_sdk.public_suite_executed(output(records),1,2))
        self.assertFalse(verify_sdk.public_suite_executed(output(records[:-1]),1,2))
        self.assertFalse(verify_sdk.public_suite_executed(output(records + [records[-1]]), 1, 2))
        self.assertFalse(verify_sdk.public_suite_executed(output(records + [{"status": "fail"}]), 1, 2))
        self.assertFalse(verify_sdk.public_suite_executed("INCOMPLETE\nPASS public_suites=1 cases=2", 1, 2))
        records[-1]['case_hash']='c'*64
        self.assertFalse(verify_sdk.public_suite_executed(output(records),1,2))
        self.assertTrue(verify_sdk.public_suite_executed('PASS public_suites=1 cases=2',1,2))
        self.assertFalse(verify_sdk.public_suite_executed('PASS public_suites=1 cases=20',1,2))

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
