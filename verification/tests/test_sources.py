"""Source integrity and hostile archive tests; no network is required."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from conformance.sources import (
    SourceError,
    _archive_manifest,
    archive_filename,
    check_sources,
    fetch_sources,
    lock_sources,
    manifest_digest,
    read_lock,
    tree_manifest,
    write_json_new,
)


PROJECTS = {"Example": {"repository": "ExampleOrg/Example", "revision": "a" * 40}}
PROJECT = PROJECTS["Example"]


class SourcesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cache = self.root / "cache"
        self.archives = self.cache / "archives"
        self.sources = self.cache / "sources"
        self.archives.mkdir(parents=True)
        self.snapshot = self.sources / "Example"
        self.snapshot.mkdir(parents=True)
        self.lock = self.root / "stack.lock.json"
        self.archive = self.archives / archive_filename("Example", PROJECT)
        self.files = {"src/code.cpp": b"one\r\ntwo\n", "LICENSE": b"license\n"}
        self.make_archive(self.files)
        for name, content in self.files.items():
            path = self.snapshot / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)

    def make_archive(self, files=None, bad=None):
        with tarfile.open(self.archive, "w:gz") as archive:
            for name, content in (files or {}).items():
                entry = tarfile.TarInfo(f"Example-{PROJECT['revision']}/{name}")
                entry.size = len(content)
                entry.mode = 0o755 if name.endswith(".sh") else 0o644
                archive.addfile(entry, io.BytesIO(content))
            if bad is not None:
                archive.addfile(bad)

    def create_lock(self):
        return lock_sources(self.sources, self.archives, self.lock, projects=PROJECTS)

    def test_real_archive_and_raw_byte_manifest_roundtrip(self):
        lock = self.create_lock()
        record = lock["projects"]["Example"]
        self.assertEqual(
            record["archive_sha256"],
            hashlib.sha256(self.archive.read_bytes()).hexdigest(),
        )
        self.assertEqual(
            record["files"]["src/code.cpp"],
            hashlib.sha256(self.files["src/code.cpp"]).hexdigest(),
        )
        self.assertEqual(
            record["source_manifest_sha256"], manifest_digest(record["files"])
        )
        self.assertEqual(read_lock(self.lock, projects=PROJECTS), lock)
        report = check_sources(
            self.sources, self.lock, archive_root=self.archives, projects=PROJECTS
        )
        self.assertEqual(report["status"], "verified")
        self.assertEqual(report["scope"], "source-integrity-only")

    def test_added_removed_and_changed_are_reported(self):
        self.create_lock()
        (self.snapshot / "LICENSE").unlink()
        (self.snapshot / "src/code.cpp").write_bytes(b"changed")
        (self.snapshot / "extra.h").write_bytes(b"new")
        report = check_sources(self.sources, self.lock, projects=PROJECTS)
        self.assertEqual(report["status"], "mismatch")
        self.assertEqual(
            report["changes"]["Example"],
            {"added": ["extra.h"], "removed": ["LICENSE"], "changed": ["src/code.cpp"]},
        )

    def test_archive_mismatch_prevents_lock_creation(self):
        (self.snapshot / "src/code.cpp").write_bytes(b"modified")
        with self.assertRaisesRegex(SourceError, "does not match"):
            self.create_lock()
        self.assertFalse(self.lock.exists())

    def test_existing_lock_and_output_are_never_overwritten(self):
        self.create_lock()
        before = self.lock.read_bytes()
        with self.assertRaisesRegex(SourceError, "overwrite"):
            self.create_lock()
        with self.assertRaisesRegex(SourceError, "overwrite"):
            write_json_new(self.lock, {})
        self.assertEqual(self.lock.read_bytes(), before)

    def test_tampered_manifest_and_duplicate_json_keys_rejected(self):
        lock = self.create_lock()
        lock["projects"]["Example"]["files"]["LICENSE"] = "0" * 64
        self.lock.write_text(json.dumps(lock), encoding="utf-8")
        with self.assertRaisesRegex(SourceError, "digest mismatch"):
            read_lock(self.lock, projects=PROJECTS)
        self.lock.write_text(
            '{"format_version":1,"format_version":1}', encoding="utf-8"
        )
        with self.assertRaisesRegex(SourceError, "Duplicate JSON"):
            read_lock(self.lock, projects=PROJECTS)

    def test_changed_cached_archive_rejected(self):
        self.create_lock()
        self.archive.write_bytes(self.archive.read_bytes() + b"changed")
        with self.assertRaisesRegex(SourceError, "Archive hash mismatch"):
            check_sources(
                self.sources, self.lock, archive_root=self.archives, projects=PROJECTS
            )

    def test_traversal_absolute_backslash_and_windows_aliases_rejected(self):
        for name in (
            "../escape",
            "/escape",
            "C:/escape",
            "src\\escape",
            "src/NUL",
            "src/name.",
        ):
            with self.subTest(name=name):
                entry = tarfile.TarInfo(f"Example-{PROJECT['revision']}/{name}")
                self.make_archive(bad=entry)
                with self.assertRaises(SourceError):
                    _archive_manifest(self.archive, PROJECT)
        self.assertFalse((self.root / "escape").exists())

    def test_archive_links_and_devices_rejected(self):
        for kind in (tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.CHRTYPE):
            with self.subTest(kind=kind):
                entry = tarfile.TarInfo(f"Example-{PROJECT['revision']}/link")
                entry.type, entry.linkname = kind, "../../outside"
                self.make_archive(bad=entry)
                with self.assertRaisesRegex(SourceError, "Unsupported archive entry"):
                    _archive_manifest(self.archive, PROJECT)

    def test_case_colliding_archive_rejected(self):
        self.make_archive({"file": b"one", "FILE": b"two"})
        with self.assertRaisesRegex(SourceError, "case-colliding"):
            _archive_manifest(self.archive, PROJECT)

    def test_offline_cached_archive_extraction_and_check(self):
        self.create_lock()
        destination = self.root / "offline-sources"
        with patch(
            "urllib.request.urlopen", side_effect=AssertionError("network forbidden")
        ):
            result = fetch_sources(
                self.cache, self.lock, destination, projects=PROJECTS, offline=True
            )
        self.assertEqual(result["status"], "verified")
        self.assertEqual(
            tree_manifest(destination / "Example"), tree_manifest(self.snapshot)
        )

    def test_offline_missing_archive_fails_without_network(self):
        self.create_lock()
        self.archive.unlink()
        with patch(
            "urllib.request.urlopen", side_effect=AssertionError("network forbidden")
        ):
            with self.assertRaisesRegex(SourceError, "unavailable offline"):
                fetch_sources(self.cache, self.lock, projects=PROJECTS, offline=True)

    def test_fetch_missing_lock_cannot_capture_or_touch_cache(self):
        destination = self.root / "new-cache"
        with patch(
            "urllib.request.urlopen", side_effect=AssertionError("network forbidden")
        ):
            with self.assertRaisesRegex(SourceError, "Missing frozen source lock"):
                fetch_sources(destination, self.lock, projects=PROJECTS)
            with self.assertRaisesRegex(SourceError, "Missing frozen source lock"):
                fetch_sources(self.cache, self.lock, projects=PROJECTS, offline=True)
        self.assertFalse(self.lock.exists())
        self.assertFalse(destination.exists())

    def test_cli_fetch_missing_lock_returns_invalid_without_output(self):
        from conformance.cli import main

        output = self.root / "fetch-report.json"
        with contextlib.redirect_stderr(io.StringIO()):
            code = main(
                [
                    "fetch",
                    "--offline",
                    "--cache",
                    str(self.cache),
                    "--lock",
                    str(self.lock),
                    "--sources",
                    str(self.sources),
                    "--output",
                    str(output),
                ]
            )
        self.assertEqual(code, 2)
        self.assertFalse(self.lock.exists())
        self.assertFalse(output.exists())

    def test_modified_existing_snapshot_is_never_replaced(self):
        self.create_lock()
        path = self.snapshot / "src/code.cpp"
        path.write_bytes(b"user content")
        with self.assertRaisesRegex(SourceError, "refusing overwrite"):
            fetch_sources(self.cache, self.lock, projects=PROJECTS, offline=True)
        self.assertEqual(path.read_bytes(), b"user content")

    def test_known_archive_digest_checked_before_extraction(self):
        self.create_lock()
        self.make_archive({"unexpected.cpp": b"bad"})
        destination = self.root / "new-sources"
        with self.assertRaisesRegex(SourceError, "Cached archive hash mismatch"):
            fetch_sources(
                self.cache, self.lock, destination, projects=PROJECTS, offline=True
            )
        self.assertFalse((destination / "Example").exists())

    def test_symlink_entry_or_ancestor_is_rejected_before_reading(self):
        # Exercise this guard on Windows hosts where creating symlinks needs privileges.
        original = Path.is_symlink
        source = self.snapshot / "src/code.cpp"
        with patch.object(
            Path, "is_symlink", lambda path: path == source or original(path)
        ):
            with self.assertRaisesRegex(SourceError, "Symlink/junction"):
                tree_manifest(self.snapshot)
        with patch.object(
            Path, "is_symlink", lambda path: path == self.sources or original(path)
        ):
            with self.assertRaisesRegex(SourceError, "Symlink/junction"):
                tree_manifest(self.snapshot)

    def test_failed_download_publishes_neither_archive_snapshot_nor_lock(self):
        self.create_lock()
        frozen = self.lock.read_bytes()
        self.archive.unlink()
        destination = self.root / "download-sources"

        class Interrupted(io.BytesIO):
            def read(self, size=-1):
                if self.tell():
                    raise OSError("simulated download interruption")
                return super().read(size)

        with patch(
            "urllib.request.urlopen", return_value=Interrupted(b"partial download")
        ):
            with self.assertRaisesRegex(OSError, "simulated download interruption"):
                fetch_sources(self.cache, self.lock, destination, projects=PROJECTS)
        self.assertFalse(self.archive.exists())
        self.assertEqual(self.lock.read_bytes(), frozen)
        self.assertFalse((destination / "Example").exists())
        self.assertEqual(list(self.archives.iterdir()), [])

    def test_expanded_limit_and_wrong_archive_root_fail_closed(self):
        with patch("conformance.sources.MAX_EXPANDED_BYTES", 1):
            with self.assertRaisesRegex(SourceError, "size limit"):
                _archive_manifest(self.archive, PROJECT)
        entry = tarfile.TarInfo("WrongRoot/file")
        self.make_archive(bad=entry)
        with self.assertRaisesRegex(SourceError, "root mismatch"):
            _archive_manifest(self.archive, PROJECT)


if __name__ == "__main__":
    unittest.main()
