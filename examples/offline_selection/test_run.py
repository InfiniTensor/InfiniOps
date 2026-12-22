"""Negative tests for importing completed offline measurements. No device needed."""
import hashlib
from pathlib import Path
import tempfile
import unittest

from run import read_suggestions, verify_coverage


class Reuse(unittest.TestCase):
    def test_complete_only(self):
        key = b"suggest-v1/test".hex()
        body = f"suggest {key} variant\n".encode()

        def seal(data):
            return data + b"complete " + hashlib.sha256(data).hexdigest().encode() + b"\n"

        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "sample.log"
            log.write_bytes(seal(body))
            self.assertEqual(read_suggestions(log), {key: "variant"})
            for invalid in (body, seal(body)[:-1], seal(body).replace(b"variant", b"other"),
                            seal(body * 2), seal(b"suggest 00 x\n"), seal(b" " * (8 << 20))):
                log.write_bytes(invalid)
                with self.assertRaises(ValueError):
                    read_suggestions(log)

    def test_provider_and_mode_identity(self):
        audit = "profile region shape mode\nverified one\nverified two\n" * 3
        bench = "profile region shape mode\neligible two\neligible one\nselected two\n" * 3
        verify_coverage(audit, bench)
        for bad in (bench.replace("eligible two", "eligible other", 1),
                    bench.replace("selected two", "selected other", 1),
                    bench.replace("mode", "other", 1),
                    bench.replace("profile ", "", 1)):
            with self.assertRaises(ValueError):
                verify_coverage(audit, bad)


if __name__ == "__main__":
    unittest.main()
