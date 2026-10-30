import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from conformance.cli import main


class CLITests(unittest.TestCase):
    def test_report_cannot_pollute_verified_source_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "sources"
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(
                    main(
                        [
                            "check",
                            "--sources",
                            str(source),
                            "--output",
                            str(source / "report.json"),
                        ]
                    ),
                    2,
                )
            self.assertFalse(source.exists())

    def test_nonobject_json_has_structured_error(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.json"
            source.write_text("[]")
            output = io.StringIO()
            with contextlib.redirect_stderr(output):
                self.assertEqual(
                    main(
                        [
                            "performance",
                            "--input",
                            str(source),
                            "--output",
                            str(Path(directory) / "report.json"),
                        ]
                    ),
                    2,
                )
            self.assertEqual(json.loads(output.getvalue())["status"], "INVALID")

    def test_source_mismatch_is_nonzero(self):
        with patch(
            "conformance.sources.check_sources",
            return_value={"status": "mismatch", "changes": {"InfiniRT": ["new.cc"]}},
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["check"]), 1)

    def test_evaluation_cannot_approve_its_own_fingerprint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.json"
            path.write_text(
                json.dumps({"phase": "evaluate", "protocol_fingerprint": "invented"})
            )
            with contextlib.redirect_stderr(io.StringIO()):
                code = main(
                    [
                        "performance",
                        "--input",
                        str(path),
                        "--output",
                        str(Path(directory) / "out.json"),
                    ]
                )
            self.assertEqual(code, 2)
            self.assertFalse((Path(directory) / "out.json").exists())

    def test_malformed_json_does_not_create_passing_report(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.json"
            path.write_text('{"phase":"calibrate","phase":"evaluate"}')
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(
                    main(
                        [
                            "performance",
                            "--input",
                            str(path),
                            "--output",
                            str(Path(directory) / "out.json"),
                        ]
                    ),
                    2,
                )
