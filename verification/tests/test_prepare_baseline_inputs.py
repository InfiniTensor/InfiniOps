"""Fixed-input acquisition and extraction negatives; never CUDA validation."""

import importlib.util
import base64
import csv
import io
import hashlib
from pathlib import Path
import tarfile
import tempfile
import unittest
import zipfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "prepare_baseline_inputs", ROOT / "tools/prepare_baseline_inputs.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class PreparationTests(unittest.TestCase):
    def test_nccl_only_unused_missing_static_archive_is_excluded(self):
        self.assertEqual(MODULE._nccl_verification_exclusions(0, ""), [])
        exclusions = MODULE._nccl_verification_exclusions(
            0, "missing     /usr/lib/x86_64-linux-gnu/libnccl_static.a\n"
        )
        self.assertEqual(exclusions[0]["status"], "missing-unused-static-library")
        for code, output in (
            (1, ""),
            (0, "missing     /usr/include/nccl.h"),
            (0, "??5??????   /usr/lib/x86_64-linux-gnu/libnccl.so.2.27.3"),
        ):
            with self.subTest(code=code, output=output):
                with self.assertRaisesRegex(ValueError, "dpkg metadata"):
                    MODULE._nccl_verification_exclusions(code, output)

    def test_cached_archive_hash_is_mandatory_even_offline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "input.whl").write_bytes(b"input")
            record = {
                "filename": "input.whl",
                "url": "https://example.invalid",
                "sha256": "0" * 64,
            }
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                MODULE.acquire(record, root, offline=True)
            record["sha256"] = hashlib.sha256(b"input").hexdigest()
            path, evidence = MODULE.acquire(record, root, offline=True)
            self.assertEqual(path.read_bytes(), b"input")
            self.assertEqual(evidence["sha256"], record["sha256"])

    def test_tar_internal_link_materialized_but_escape_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            record = {"repository": "org/repo", "revision": "abc"}
            for target in ("file", "../../outside"):
                archive = root / ("ok.tar.gz" if target == "file" else "bad.tar.gz")
                with tarfile.open(archive, "w:gz") as output:
                    file = tarfile.TarInfo("repo-abc/file")
                    file.size = 4
                    output.addfile(file, io.BytesIO(b"data"))
                    link = tarfile.TarInfo("repo-abc/link")
                    link.type = tarfile.SYMTYPE
                    link.linkname = target
                    output.addfile(link)
                destination = root / archive.stem
                destination.mkdir()
                if target == "file":
                    MODULE.extract_tar(archive, destination, record)
                    self.assertEqual((destination / "link").read_bytes(), b"data")
                    self.assertFalse((destination / "link").is_symlink())
                else:
                    with self.assertRaisesRegex(ValueError, "escapes archive root"):
                        MODULE.extract_tar(archive, destination, record)
                    self.assertEqual(list(destination.iterdir()), [])

    def test_wheel_path_traversal_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "bad.whl"
            output = root / "output"
            output.mkdir()
            with zipfile.ZipFile(archive, "w") as wheel:
                wheel.writestr("normal.py", "x=1")
                wheel.writestr("../escaped", "bad")
            with self.assertRaises(ValueError):
                MODULE.extract_wheel(archive, output)
            self.assertEqual(list(output.iterdir()), [])

    def test_deployed_package_record_is_verified_before_copy_and_not_called_wheel_verified(
        self,
    ):
        from conformance import baseline_build

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            site = root / "venv/lib/python3.12/site-packages"
            package = site / "flashinfer_jit_cache"
            package.mkdir(parents=True)
            metadata = site / "flashinfer_jit_cache-0.6.7+cu128.dist-info"
            metadata.mkdir()
            binary = package / "jit_cache/sampling/sampling.so"
            binary.parent.mkdir(parents=True)
            binary.write_bytes(b"binary")
            (metadata / "METADATA").write_text(
                "Name: flashinfer-jit-cache\nVersion: 0.6.7+cu128\n"
            )
            record = metadata / "RECORD"
            with record.open("w", newline="") as stream:
                writer = csv.writer(stream)
                for path in (binary, metadata / "METADATA"):
                    encoded = (
                        base64.urlsafe_b64encode(
                            hashlib.sha256(path.read_bytes()).digest()
                        )
                        .decode()
                        .rstrip("=")
                    )
                    writer.writerow(
                        [
                            path.relative_to(site).as_posix(),
                            "sha256=" + encoded,
                            path.stat().st_size,
                        ]
                    )
                writer.writerow([record.relative_to(site).as_posix(), "", ""])
            with patch.dict(
                baseline_build.LIBRARY_SHA256,
                sampling=hashlib.sha256(b"binary").hexdigest(),
            ):
                evidence = MODULE.stage_installed_package(
                    site, root / "staged", "sampling"
                )
                self.assertFalse(evidence["archive_sha256_verified"])
                self.assertEqual(evidence["source"], "deployed-fixed-binary-tree")
                binary.write_bytes(b"corrupted")
                with self.assertRaisesRegex(ValueError, "RECORD hash mismatch"):
                    MODULE.stage_installed_package(site, root / "bad", "sampling")
                self.assertFalse((root / "bad").exists())


if __name__ == "__main__":
    unittest.main()
