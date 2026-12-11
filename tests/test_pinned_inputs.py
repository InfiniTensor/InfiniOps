"""Source-package defaults retain the per-file immutable-input checks."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class PinnedInputsTests(unittest.TestCase):
    def test_product_default_explicit_root_and_changed_source(self):
        cmake = os.environ.get('INFINIOPS_TEST_CMAKE') or shutil.which('cmake')
        if not cmake:
            self.skipTest('CMake required')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            snapshot = root / 'providers/lm_native'
            (snapshot / 'src/native').mkdir(parents=True)
            (snapshot / 'source-manifest.json').write_text('{}')
            kernel = snapshot / 'src/native/kernel.h'
            kernel.write_bytes(b'fixed input\n')
            manifest = root / 'input.sha256'
            manifest.write_text(hashlib.sha256(kernel.read_bytes()).hexdigest() + ' native/kernel.h\n')
            script = root / 'test.cmake'
            helper = ROOT / 'providers/common/cuda_style/PinnedInputs.cmake'
            def run(source):
                script.write_text(f'set(PROJECT_SOURCE_DIR "{root.as_posix()}")\n'
                                  f'include("{helper.as_posix()}")\n'
                                  f'infiniops_stage_cuda_style_inputs("{source}" "{manifest.as_posix()}" '
                                  f'"{(root / "output").as_posix()}" "fixture")\n')
                return subprocess.run([cmake, '-P', str(script)], capture_output=True, text=True)
            self.assertEqual(run('').returncode, 0)
            self.assertEqual((root / 'output/native/kernel.h').read_bytes(), b'fixed input\n')
            self.assertEqual(run(snapshot.as_posix()).returncode, 0)
            kernel.write_bytes(b'changed input\n')
            bad = run('')
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn('source hash mismatch', bad.stderr)
            (snapshot / 'source-manifest.json').unlink()
            missing = run('')
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn('requires a fixed InfiniOps source snapshot', missing.stderr)


if __name__ == '__main__':
    unittest.main()
