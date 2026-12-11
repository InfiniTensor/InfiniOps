import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


PROBE = Path(__file__).resolve().parents[1] / "tools/probe_dtk_gemm_context.py"
CC = shutil.which("cc")


@unittest.skipUnless(sys.platform == "linux" and CC, "requires a Linux C compiler and ELF loader")
class DtkSymbolProvenanceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.provider = self.compile("libtransitive_driver.so", "int cuInit(unsigned flags) { return 19; }")
        driver = self.compile(
            "liblocked_driver.so",
            "int cuCtxGetCurrent(void **context) { *context = 0; return 0; }",
            "-Wl,--no-as-needed", str(self.provider),
        )
        runtime = self.compile("liblocked_runtime.so", "int cudaGetDevice(int *device) { return 23; }")
        blas = self.compile("liblocked_blas.so", "int cublasCreate_v2(void **handle) { return 29; }")
        self.entries = {role: self.lock(path)
                        for role, path in (("driver", driver), ("runtime", runtime), ("blas", blas))}

    def compile(self, filename, source, *links):
        target = self.root / filename
        subprocess.run([CC, "-shared", "-fPIC", "-x", "c", "-", "-x", "none", "-o", str(target), *links],
                       input=source, capture_output=True, text=True, check=True, timeout=30)
        return target

    @staticmethod
    def lock(path):
        return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    def probe(self, *args):
        lock = self.root / "libraries.json"
        lock.write_text(json.dumps(self.entries))
        return subprocess.run([sys.executable, "-I", "-B", str(PROBE), "--libraries-lock", str(lock), *args],
                              capture_output=True, text=True, timeout=30)

    def test_loader_reports_transitive_resolution_and_rejects_it_before_execution(self):
        result = self.probe()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        expected = self.entries["driver"]["path"]
        self.assertEqual(report["symbol_providers"]["driver"]["cuCtxGetCurrent"], expected)
        self.assertEqual(report["unpinned_symbol_providers"]["driver"]["cuInit"],
                         {"expected": expected, "actual": str(self.provider)})
        blocked = self.probe("--ordinal", "0", "--pci-bdf", "0000:f5:00.0")
        self.assertNotEqual(blocked.returncode, 0)
        self.assertIn("DTK symbols resolved from unpinned providers", blocked.stderr)

    def test_explicit_transitive_provider_requires_fixed_bytes(self):
        self.entries["driver"]["symbol_providers"] = {"cuInit": self.lock(self.provider)}
        result = self.probe()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["symbol_providers"]["driver"]["cuInit"], str(self.provider))
        self.assertEqual(report["unpinned_symbol_providers"]["driver"], {})
        self.entries["driver"]["symbol_providers"]["cuInit"]["sha256"] = "0" * 64
        rejected = self.probe()
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("Locked driver/cuInit hash changed", rejected.stderr)

    def test_blas_resolves_runtime_calls_without_a_direct_elf_dependency(self):
        blas = self.compile(
            "libuses_locked_runtime.so",
            "extern int cudaGetDevice(int *); "
            "int cublasCreate_v2(void **handle) { int device; return cudaGetDevice(&device); }",
        )
        self.entries["blas"] = self.lock(blas)
        result = self.probe()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["symbol_providers"]["blas"]["cublasCreate_v2"], str(blas))
        self.assertFalse(report["unpinned_symbol_providers"]["runtime"])


if __name__ == "__main__":
    unittest.main()
