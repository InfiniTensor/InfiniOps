"""Installed SDK consumers accept source recipes and expanded external data."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).with_name("generate_cuda_component_cases.py")


class SuiteInputTests(unittest.TestCase):
    def test_consumer_fixture_equivalence(self):
        sys.path.insert(0, str(ROOT / "tools"))
        self.addCleanup(sys.path.pop, 0)
        from generate_suites import read_suite

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "calls.inc"
            external = Path(tmp) / "data.json"
            for fixture in sorted((ROOT / "suites").glob("*/*.json")):
                if "generator" not in json.loads(fixture.read_bytes()):
                    continue
                contract = ROOT / "contracts" / fixture.relative_to(ROOT / "suites")
                with self.subTest(fixture=fixture.name):
                    def render(path):
                        return subprocess.run(
                            [sys.executable, "-B", str(SCRIPT), str(ROOT / "tools"),
                             str(contract), str(path), str(out), "testing::run_nvidia_tensor_cases"],
                            capture_output=True, text=True, timeout=30)

                    result = render(fixture)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    expected = out.read_bytes()
                    self.assertTrue(expected)
                    out.unlink()
                    external.write_bytes(fixture.read_bytes())
                    rejected = render(external)
                    self.assertNotEqual(rejected.returncode, 0)
                    self.assertIn("external suites must contain expanded cases", rejected.stderr)
                    self.assertFalse(out.exists())
                    external.write_text(json.dumps(read_suite(fixture)), encoding="utf-8")
                    result = render(external)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(out.read_bytes(), expected)
