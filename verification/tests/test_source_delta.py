"""Exact source transfer and failure isolation; no network or compiler needed."""

import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from conformance import source_delta as delta
from conformance.sources import SourceError, tree_manifest


class SourceDeltaTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.old = {
            "keep/nested.h": b"same\x00\xff",
            "change.cc": b"old\r\n",
            "remove.cc": b"gone",
        }
        self.new = {
            "keep/nested.h": b"same\x00\xff",
            "change.cc": b"new\n",
            "add/new.cu": b"added",
        }
        self.parent_archive, self.parent_manifest = self.full("parent", self.old)
        self.target_archive, self.target_manifest = self.full("target", self.new)
        self.delta = self.root / "delta.tar.gz"
        self.parent_output = self.root / "parent-output"
        self.parent = self.parent_output / "source"
        self.restore(self.parent_archive, self.parent_manifest, self.parent_output)

    def full(self, label, files):
        archive = self.root / (label + ".tar.gz")
        manifest = self.root / (label + ".manifest.json")
        with tarfile.open(archive, "w:gz") as stream:
            for name, data in files.items():
                info = tarfile.TarInfo("InfiniOps-next/" + name)
                info.size, info.mode = len(data), 0o644
                stream.addfile(info, io.BytesIO(data))
        manifest.write_text(
            json.dumps(
                {
                    name: hashlib.sha256(data).hexdigest()
                    for name, data in files.items()
                },
                indent=2,
            )
            + "\n"
        )
        return archive, manifest

    def restore(self, archive, manifest, output):
        return delta.restore_snapshot(
            archive,
            manifest,
            output,
            expected_archive_sha256=delta.sha256_file(archive),
            expected_manifest_sha256=delta.sha256_file(manifest),
        )

    def pack(self):
        return delta.pack_delta(
            self.parent_archive,
            self.parent_manifest,
            self.target_archive,
            self.target_manifest,
            self.delta,
        )

    def apply(self, output=None, archive=None):
        archive = archive or self.delta
        return delta.apply_delta(
            archive,
            self.parent,
            output or self.root / "applied",
            expected_delta_sha256=delta.sha256_file(archive),
            expected_parent_manifest_sha256=delta.sha256_file(self.parent_manifest),
            expected_target_manifest_sha256=delta.sha256_file(self.target_manifest),
        )

    def rewrite_delta(self, mutate):
        entries = []
        with tarfile.open(self.delta, "r:gz") as stream:
            for member in stream:
                entries.append((member, stream.extractfile(member).read()))
        altered = self.root / "altered.tar.gz"
        with tarfile.open(altered, "w:gz") as stream:
            for member, data in mutate(entries):
                member.size = len(data)
                stream.addfile(member, io.BytesIO(data))
        return altered

    def test_roundtrip_complete_tree_and_explicit_provenance(self):
        packed = self.pack()
        before = tree_manifest(self.parent)
        self.assertEqual(packed["changed_or_new_count"], 2)
        self.assertEqual(packed["removed_count"], 1)
        report = self.apply()
        output = self.root / "applied/source"
        self.assertEqual(
            tree_manifest(output), json.loads(self.target_manifest.read_text())
        )
        self.assertEqual(tree_manifest(self.parent), before)
        self.assertFalse(report["remote_full_archive_bytes_verified"])
        self.assertFalse(report["sdk_qualified"])
        self.assertEqual(
            report["target"]["full_archive_sha256"],
            delta.sha256_file(self.target_archive),
        )
        self.assertTrue(
            json.loads((self.root / "parent-output/report.json").read_text())[
                "remote_full_archive_bytes_verified"
            ]
        )
        # Unchanged members are copied, never shared hard links with the parent.
        (output / "keep/nested.h").write_bytes(b"changed target")
        self.assertEqual(
            (self.parent / "keep/nested.h").read_bytes(), self.old["keep/nested.h"]
        )

    def test_zero_change_delta_still_verifies_complete_parent(self):
        delta.pack_delta(
            self.parent_archive,
            self.parent_manifest,
            self.parent_archive,
            self.parent_manifest,
            self.delta,
        )
        report = delta.apply_delta(
            self.delta,
            self.parent,
            self.root / "same",
            expected_delta_sha256=delta.sha256_file(self.delta),
            expected_parent_manifest_sha256=delta.sha256_file(self.parent_manifest),
            expected_target_manifest_sha256=delta.sha256_file(self.parent_manifest),
        )
        self.assertEqual(report["changed_or_new_count"], 0)
        self.assertEqual(
            tree_manifest(self.root / "same/source"), tree_manifest(self.parent)
        )

    def test_parent_missing_changed_extra_and_empty_directory_rejected(self):
        self.pack()
        for kind in ("missing", "changed", "extra", "empty-directory"):
            with self.subTest(kind=kind):
                if kind == "missing":
                    (self.parent / "change.cc").unlink()
                elif kind == "changed":
                    (self.parent / "change.cc").write_bytes(b"polluted")
                elif kind == "extra":
                    (self.parent / "extra.cc").write_bytes(b"stale")
                else:
                    (self.parent / "stale-empty").mkdir()
                before = tree_manifest(self.parent)
                with self.assertRaises(SourceError):
                    self.apply()
                self.assertEqual(tree_manifest(self.parent), before)
                self.assertFalse((self.root / "applied").exists())
                (self.parent / "change.cc").write_bytes(self.old["change.cc"])
                (self.parent / "extra.cc").unlink(missing_ok=True)
                if (self.parent / "stale-empty").exists():
                    (self.parent / "stale-empty").rmdir()

    def test_parent_file_and_directory_symlinks_rejected(self):
        self.pack()
        for directory in (False, True):
            with self.subTest(directory=directory):
                link = self.parent / "link"
                try:
                    link.symlink_to(
                        self.parent / ("keep" if directory else "change.cc"),
                        target_is_directory=directory,
                    )
                except OSError as error:
                    self.skipTest(f"Host does not permit symlinks: {error}")
                try:
                    with self.assertRaises(SourceError):
                        self.apply()
                    self.assertFalse((self.root / "applied").exists())
                finally:
                    link.unlink()

    def test_unsafe_and_case_colliding_manifests_rejected(self):
        for names in (
            ("../escape",),
            ("a\\b",),
            ("C:escape",),
            ("aux.txt",),
            ("A/x", "a/y"),
            ("a", "a/b"),
            ("a/./b",),
            ("a//b",),
        ):
            with self.subTest(names=names):
                self.target_manifest.write_text(
                    json.dumps({name: "a" * 64 for name in names})
                )
                with self.assertRaises(SourceError):
                    self.pack()
                self.assertFalse(self.delta.exists())

    def test_full_archive_must_exactly_match_manifest(self):
        for mutation in ("missing", "extra", "changed"):
            with self.subTest(mutation=mutation):
                contents = dict(self.new)
                if mutation == "missing":
                    del contents["change.cc"]
                elif mutation == "extra":
                    contents["extra"] = b"bad"
                else:
                    contents["change.cc"] = b"bad"
                self.target_archive, _ = self.full("bad-" + mutation, contents)
                with self.assertRaises(SourceError):
                    self.pack()
                self.assertFalse(self.delta.exists())

    def test_delta_missing_extra_changed_payload_and_removed_list_rejected(self):
        self.pack()
        for mutation in ("missing", "extra", "changed", "removed"):
            with self.subTest(mutation=mutation):

                def mutate(entries):
                    result = []
                    for member, data in entries:
                        if mutation == "missing" and member.name == "payload/change.cc":
                            continue
                        if mutation == "changed" and member.name == "payload/change.cc":
                            data = b"tampered"
                        if mutation == "removed" and member.name == "delta.json":
                            obj = json.loads(data)
                            obj["removed"] = []
                            data = json.dumps(obj).encode()
                        result.append((member, data))
                    if mutation == "extra":
                        result.append((tarfile.TarInfo("payload/stale"), b"extra"))
                    return result

                altered = self.rewrite_delta(mutate)
                before = tree_manifest(self.parent)
                with self.assertRaises(SourceError):
                    self.apply(archive=altered)
                self.assertEqual(tree_manifest(self.parent), before)
                self.assertFalse((self.root / "applied").exists())

    def test_delta_unsafe_duplicate_and_link_members_rejected(self):
        self.pack()
        for mutation in ("traversal", "duplicate", "symlink", "hardlink"):
            with self.subTest(mutation=mutation):

                def mutate(entries):
                    member = tarfile.TarInfo(
                        "../escape" if mutation == "traversal" else "payload/link"
                    )
                    if mutation == "duplicate":
                        return entries + [entries[0]]
                    if mutation in ("symlink", "hardlink"):
                        member.type = (
                            tarfile.SYMTYPE
                            if mutation == "symlink"
                            else tarfile.LNKTYPE
                        )
                        member.linkname = "/outside"
                    return entries + [(member, b"")]

                altered = self.rewrite_delta(mutate)
                with self.assertRaises(SourceError):
                    self.apply(archive=altered)
                self.assertFalse((self.root / "escape").exists())

    def test_external_hashes_are_required_and_checked(self):
        self.pack()
        good = {
            "expected_delta_sha256": delta.sha256_file(self.delta),
            "expected_parent_manifest_sha256": delta.sha256_file(self.parent_manifest),
            "expected_target_manifest_sha256": delta.sha256_file(self.target_manifest),
        }
        for key in good:
            with self.subTest(key=key):
                bad = dict(good, **{key: "0" * 64})
                with self.assertRaises(SourceError):
                    delta.apply_delta(
                        self.delta, self.parent, self.root / "applied", **bad
                    )

    def test_existing_and_overlapping_outputs_are_never_modified(self):
        self.pack()
        with self.assertRaises(SourceError):
            self.pack()
        for output in (self.parent_output, self.parent / "nested", self.parent.parent):
            before = tree_manifest(self.parent)
            with self.assertRaises(SourceError):
                self.apply(output)
            self.assertEqual(tree_manifest(self.parent), before)

    def test_parent_mutation_during_copy_prevents_publication(self):
        self.pack()
        original = delta.shutil.copyfile

        def mutate(source, target, **kwargs):
            original(source, target, **kwargs)
            (self.parent / "change.cc").write_bytes(b"concurrent contamination")

        with patch.object(delta.shutil, "copyfile", side_effect=mutate):
            with self.assertRaises(SourceError):
                self.apply()
        self.assertFalse((self.root / "applied").exists())

    def test_copy_corruption_prevents_verified_report(self):
        self.pack()
        original = delta.shutil.copyfile

        def corrupt(source, target, **kwargs):
            original(source, target, **kwargs)
            target.write_bytes(b"bad copy")

        before = tree_manifest(self.parent)
        with patch.object(delta.shutil, "copyfile", side_effect=corrupt):
            with self.assertRaises(SourceError):
                self.apply()
        self.assertEqual(tree_manifest(self.parent), before)
        self.assertFalse((self.root / "applied").exists())

    def test_full_restore_is_separate_and_never_overwrites(self):
        report = self.restore(
            self.target_archive, self.target_manifest, self.root / "restored"
        )
        self.assertTrue(report["remote_full_archive_bytes_verified"])
        self.assertEqual(
            tree_manifest(self.root / "restored/source"),
            json.loads(self.target_manifest.read_text()),
        )
        with self.assertRaises(SourceError):
            self.restore(
                self.target_archive, self.target_manifest, self.root / "restored"
            )

    def test_prebuild_check_rejects_later_pollution(self):
        self.pack()
        self.apply()
        args = (self.root / "applied/source", self.root / "applied/manifest.json")
        expected = delta.sha256_file(self.target_manifest)
        self.assertEqual(
            delta.check_snapshot(*args, expected_manifest_sha256=expected)[
                "file_count"
            ],
            3,
        )
        (args[0] / "stale-generated.cc").write_bytes(b"unexpected build output")
        with self.assertRaises(SourceError):
            delta.check_snapshot(*args, expected_manifest_sha256=expected)

    def test_cli_failure_has_nonzero_exit_and_no_verified_output(self):
        self.pack()
        (self.parent / "extra.cc").write_bytes(b"stale")
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "conformance.source_delta",
                "apply",
                "--archive",
                str(self.delta),
                "--parent-root",
                str(self.parent),
                "--output",
                str(self.root / "cli-output"),
                "--expected-delta-sha256",
                delta.sha256_file(self.delta),
                "--expected-parent-manifest-sha256",
                delta.sha256_file(self.parent_manifest),
                "--expected-target-manifest-sha256",
                delta.sha256_file(self.target_manifest),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertEqual(json.loads(result.stderr)["status"], "FAILED")
        self.assertFalse((self.root / "cli-output").exists())


if __name__ == "__main__":
    unittest.main()
