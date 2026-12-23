"""Source-package defaults retain the per-file immutable-input checks."""
import hashlib
import json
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
            snapshot = root / 'providers/donor'
            (snapshot / 'src/native').mkdir(parents=True)
            index = root / 'providers/common/pinned/1ca4777.inputs'
            index.parent.mkdir(parents=True)
            record = 'src/native/kernel.h providers/donor/src/native/kernel.h\n'
            index.write_text(record)
            kernel = snapshot / 'src/native/kernel.h'
            kernel.write_bytes(b'fixed input\n')
            manifest = root / 'input.sha256'
            manifest.write_text(hashlib.sha256(kernel.read_bytes()).hexdigest() + ' native/kernel.h\n')
            script = root / 'test.cmake'
            helper = root / 'providers/common/cuda_style/PinnedInputs.cmake'
            helper.parent.mkdir()
            shutil.copyfile(ROOT / helper.relative_to(root), helper)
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
            index.write_text(record * 2)
            self.assertIn('Duplicate pinned source', run('').stderr)
            index.write_text('src/native/kernel.h providers/../secret\n')
            self.assertIn('Invalid pinned input mapping', run('').stderr)
            index.write_text('')
            missing = run('')
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn('Unknown pinned source', missing.stderr)

    def test_default_inputs_cover_every_matching_consumer_lock(self):
        """An installed-framework adapter may consume a header absent from a provider lock."""
        index = ROOT / 'providers/common/pinned/1ca4777.inputs'
        lock = ROOT / 'profiles/infini_lm/inputs/stack.lock.json'
        if not index.parent.is_dir() or not lock.parent.parent.is_dir():
            self.skipTest('requires the shared provider inputs and fixed profile')
        original = json.loads(lock.read_bytes())['projects']['InfiniOps']['files']
        # Limit this check to the imported closure. A vendor-specific input may
        # be part of the upstream release but absent from the source product.
        names = dict(line.split() for line in index.read_text().splitlines())
        profile = lock.parent / 'compatibility.inputs'
        imported = set(names)
        if profile.is_file():
            imported.update(line.split()[0] for line in profile.read_text().splitlines())
        for parent in ('providers', 'legacy'):
            for path in (ROOT / parent).rglob('*.sha256'):
                for line in path.read_text().splitlines():
                    if not line:
                        continue
                    digest, relative = line.split(maxsplit=1)
                    key = 'src/' + relative
                    if key in imported and original.get(key) == digest:
                        self.assertIn(key, names, str(path))
                        owner = ROOT / names[key]
                        if parent == "providers":
                            package = path.relative_to(ROOT).parts[1]
                            self.assertIn(Path(names[key]).parts[1], ("common", package), str(path))
                        self.assertEqual(hashlib.sha256(owner.read_bytes()).hexdigest(), digest, str(path))


if __name__ == '__main__':
    unittest.main()
