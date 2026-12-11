import hashlib
from pathlib import Path
import tempfile
import unittest

from tools.verify_a100_archive_recovery import (
    select_external_libraries,
    verify_build_inputs,
    verify_python_dependencies,
)
from conformance.sources import manifest_digest, sha256_file


class A100ArchiveRecoveryTests(unittest.TestCase):
    def test_relocated_dependencies_still_match_the_original_tree(self):
        with tempfile.TemporaryDirectory() as directory:
            site = Path(directory).resolve()
            payload = site / "fixed_package.py"
            payload.write_bytes(b"locked package contents")
            files = {payload.name: sha256_file(payload)}
            lock = {"site": str(site / "absent-original"), "files": files,
                    "manifest_sha256": manifest_digest(files)}
            self.assertEqual(verify_python_dependencies(lock, site), {**lock, "site": str(site)})
            self.assertNotEqual(lock["site"], str(site))
            payload.write_bytes(b"different package contents")
            with self.assertRaisesRegex(ValueError, "Frozen Python dependencies changed"):
                verify_python_dependencies(lock, site)

    def test_runtime_file_overrides_require_the_frozen_binary_contents(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            cuda_dir, original = root / "toolkit", root / "absent-original"
            cuda_dir.mkdir()
            cuda_runtime = cuda_dir / "libcudart.so.12.9.79"
            cuda_driver = root / "libcuda.so.595.71.05"
            nccl = root / "libnccl.so.2"
            for file in (cuda_runtime, cuda_driver, nccl):
                file.write_bytes(file.name.encode())
            lock = {"files": {str(original / p.name): sha256_file(p)
                              for p in (cuda_runtime, cuda_driver, nccl)}}
            libraries, search_dirs = select_external_libraries(lock, nccl, cuda_dir, cuda_driver)
            self.assertEqual(libraries, {p: sha256_file(p) for p in (cuda_runtime, cuda_driver, nccl)})
            self.assertEqual(search_dirs, [str(cuda_dir)])
            cuda_runtime.write_bytes(b"a same-named incompatible toolkit library")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                select_external_libraries(lock, nccl, cuda_dir, cuda_driver)

    def test_archived_build_locks_preserve_the_original_build_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            archived, receipt = root / "archived", root / "receipt"
            archived.mkdir()
            receipt.mkdir()
            files = {"include/infini/ops.h": "a" * 64}
            sdk = {"files": files, "manifest_sha256": manifest_digest(files)}
            build = {"sdk_before": sdk, "sdk_after": sdk, "config": {}, "inputs_after": {}}
            expected = {}
            for kind in ("source", "dependencies"):
                data = kind.encode()
                name = kind + ".lock.json"
                (archived / name).write_bytes(data)
                build["config"][kind + "_lock"] = str(root / "absent-original" / name)
                expected[kind] = hashlib.sha256(data).hexdigest()
                build["inputs_after"][kind + "_lock_sha256"] = expected[kind]
            self.assertEqual(verify_build_inputs(receipt, build, files, archived), expected)
            self.assertEqual((receipt / "source.lock.json").read_bytes(), b"source")
            (archived / "dependencies.lock.json").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify_build_inputs(receipt, build, files, archived)
