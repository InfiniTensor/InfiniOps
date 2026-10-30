import tempfile
import unittest
from pathlib import Path

from conformance.io import read_json, write_json


class IOTests(unittest.TestCase):
    def test_duplicate_nonfinite_and_overwrite_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            for content in ('{"a":1,"a":2}', '{"a":NaN}'):
                path.write_text(content)
                with self.assertRaises(ValueError):
                    read_json(path)
            with self.assertRaises(FileExistsError):
                write_json(path, {"status": "PASS"})
