"""Compile the actual legacy Make overloads and execute the host matrix."""
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[2]


class LegacyMakeSignaturesTest(unittest.TestCase):
    def test_real_header_matrix(self):
        compiler = shutil.which("g++") or shutil.which("clang++")
        if compiler is None:
            self.skipTest("C++17 host compiler unavailable")
        includes = ["legacy/include", "legacy/frozen/infiniops-1ca4777/src", "include",
                    ".build/rt-prefix/include", ".build/rt-source/src"]
        if not all((ROOT / p).is_dir() for p in includes):
            self.skipTest("local InfiniRT headers/source unavailable")
        with TemporaryDirectory() as temp:
            executable = Path(temp) / ("test.exe" if os.name == "nt" else "test")
            command = [compiler, "-std=c++17", "-pedantic-errors", "-pthread"]
            command += ["-I" + str(ROOT / p) for p in includes]
            command += [str(ROOT / "legacy/tests/test_legacy_make_signatures.cc"),
                        str(ROOT / ".build/rt-source/src/tensor_view.cc"), "-o", str(executable)]
            compiled = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            result = subprocess.run([str(executable)], check=True, capture_output=True, text=True)
            self.assertEqual(result.stdout.strip(), "LEGACY_MAKE_SIGNATURE_MATRIX_PASSED calls=60")


if __name__ == "__main__":
    unittest.main()
