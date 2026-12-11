"""Exact path/byte source deltas, with independent parents and explicit provenance.

Run ``python -m conformance.source_delta --help`` from verification/. A published
output is a new container with source/ and report.json; only a VERIFIED report
permits consumption. Never apply to a checkout, SDK, or populated destination.
The content manifests cover paths and bytes, not timestamps, ACLs, or tar bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tarfile
import tempfile

from .sources import (
    MAX_ARCHIVE_BYTES,
    MAX_EXPANDED_BYTES,
    SourceError,
    _no_symlink,
    _pairs,
    _publish_file,
    _safe_relative,
    manifest_digest,
    sha256_file,
    tree_manifest,
)

MAX_JSON_BYTES = 16 * 1024 * 1024
FORMAT = "infiniops-exact-source-delta-v1"
METADATA = {"delta.json", "parent.manifest.json", "target.manifest.json"}


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _hash(value):
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise SourceError("Invalid SHA256 identity")
    return value


def _json(data):
    if len(data) > MAX_JSON_BYTES:
        raise SourceError("JSON size limit exceeded")

    def invalid(value):
        raise SourceError(f"Non-finite JSON: {value}")

    return json.loads(data, object_pairs_hook=_pairs, parse_constant=invalid)


def _regular(path):
    path = _no_symlink(path)
    if not stat.S_ISREG(path.stat().st_mode):
        raise SourceError(f"Not a regular file: {path}")
    return path


def _directories(files):
    result = set()
    for name in files:
        parts = _safe_relative(name).parts
        result.update("/".join(parts[:i]) for i in range(1, len(parts)))
    return result


def _manifest(data):
    files = _json(data)
    if not isinstance(files, dict) or not files:
        raise SourceError("A nonempty complete file manifest is required")
    for name, digest in files.items():
        _safe_relative(name)
        _hash(digest)
    directories = _directories(files)
    if directories & files.keys():
        raise SourceError("Manifest has a file/directory conflict")
    names = list(files) + sorted(directories)
    if len({name.casefold() for name in names}) != len(names):
        raise SourceError("Manifest has a case-colliding path")
    return dict(sorted(files.items()))


def _manifest_input(path):
    path = _regular(path)
    if path.stat().st_size > MAX_JSON_BYTES:
        raise SourceError("Manifest size limit exceeded")
    raw = path.read_bytes()
    return raw, _manifest(raw)


def verify_tree(root, files):
    """Reject missing, changed, extra files, extra empty directories and links."""
    root = _no_symlink(root)
    actual = tree_manifest(root)
    if actual != files:
        raise SourceError(
            "Source tree mismatch: "
            + json.dumps(
                {
                    "added": sorted(actual.keys() - files.keys()),
                    "missing": sorted(files.keys() - actual.keys()),
                    "changed": sorted(
                        n for n in actual.keys() & files.keys() if actual[n] != files[n]
                    ),
                }
            )
        )
    directories = set()
    for folder, children, _ in os.walk(root, followlinks=False):
        for child in children:
            path = _no_symlink(Path(folder) / child)
            directories.add(path.relative_to(root).as_posix())
    if directories != _directories(files):
        raise SourceError("Source tree has extra or missing directories")


def _members(archive):
    archive = _regular(archive)
    if archive.stat().st_size > MAX_ARCHIVE_BYTES:
        raise SourceError("Archive size limit exceeded")
    # The caller must keep the TarFile alive while reading returned members.
    stream = tarfile.open(archive, "r:gz")
    try:
        seen, folded, total = {}, set(), 0
        for member in stream:
            _safe_relative(member.name)
            if not member.isfile() or member.issym() or member.islnk():
                raise SourceError(
                    f"Only regular archive files are allowed: {member.name}"
                )
            if member.name in seen or member.name.casefold() in folded:
                raise SourceError(f"Duplicate archive member: {member.name}")
            total += member.size
            if member.size < 0 or total > MAX_EXPANDED_BYTES:
                raise SourceError("Expanded archive size limit exceeded")
            seen[member.name] = member
            folded.add(member.name.casefold())
        return stream, seen
    except BaseException:
        stream.close()
        raise


def _read_member(stream, member, destination=None):
    digest, count = hashlib.sha256(), 0
    output = None
    try:
        if destination is not None:
            destination.parent.mkdir(parents=True, exist_ok=True)
            output = destination.open("xb")
        with stream.extractfile(member) as content:
            for chunk in iter(lambda: content.read(1024 * 1024), b""):
                count += len(chunk)
                digest.update(chunk)
                if output is not None:
                    output.write(chunk)
    finally:
        if output is not None:
            output.close()
    if count != member.size:
        raise SourceError(f"Truncated archive member: {member.name}")
    return digest.hexdigest()


def _full_archive(archive, files, root_name, destination=None):
    if len(_safe_relative(root_name).parts) != 1:
        raise SourceError("Archive root must be one safe path component")
    stream, members = _members(archive)
    with stream:
        expected = {root_name + "/" + name: name for name in files}
        if members.keys() != expected.keys():
            raise SourceError("Full archive file set does not match complete manifest")
        for name, relative in expected.items():
            target = destination / relative if destination is not None else None
            if _read_member(stream, members[name], target) != files[relative]:
                raise SourceError(f"Full archive content mismatch: {relative}")


def _changes(parent, target):
    changed = sorted(n for n in target if parent.get(n) != target[n])
    removed = sorted(parent.keys() - target.keys())
    return changed, removed


def _identity(archive_hash, raw, files):
    return {
        "full_archive_sha256": archive_hash,
        "manifest_sha256": _digest(raw),
        "file_set_sha256": manifest_digest(files),
        "file_count": len(files),
    }


def pack_delta(
    parent_archive,
    parent_manifest,
    target_archive,
    target_manifest,
    output,
    *,
    archive_root="InfiniOps-next",
):
    """Verify both local full archives, then publish only exact changed/new bytes."""
    output = _no_symlink(output)
    if output.exists():
        raise SourceError(f"Refusing to overwrite: {output}")
    parent_raw, parent = _manifest_input(parent_manifest)
    target_raw, target = _manifest_input(target_manifest)
    parent_archive, target_archive = _regular(parent_archive), _regular(target_archive)
    parent_hash, target_hash = sha256_file(parent_archive), sha256_file(target_archive)
    _full_archive(parent_archive, parent, archive_root)
    _full_archive(target_archive, target, archive_root)
    changed, removed = _changes(parent, target)
    descriptor = {
        "format": FORMAT,
        "archive_root": archive_root,
        "parent": _identity(parent_hash, parent_raw, parent),
        "target": _identity(target_hash, target_raw, target),
        "changed_or_new": changed,
        "removed": removed,
        "producer_full_archives_verified": True,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".source-delta-", dir=output.parent)
    os.close(fd)
    staged = Path(temporary)
    try:
        with tarfile.open(staged, "w:gz") as result:
            for name, raw in (
                ("delta.json", json.dumps(descriptor, sort_keys=True).encode()),
                ("parent.manifest.json", parent_raw),
                ("target.manifest.json", target_raw),
            ):
                entry = tarfile.TarInfo(name)
                entry.size, entry.mode = len(raw), 0o644
                result.addfile(entry, io.BytesIO(raw))
            stream, members = _members(target_archive)
            with stream:
                for name in changed:
                    member = members[archive_root + "/" + name]
                    entry = tarfile.TarInfo("payload/" + name)
                    entry.size, entry.mode = member.size, 0o644
                    with stream.extractfile(member) as raw:
                        result.addfile(entry, raw)
        if (
            sha256_file(parent_archive) != parent_hash
            or sha256_file(target_archive) != target_hash
        ):
            raise SourceError("Full archive changed during delta capture")
        if (
            _regular(parent_manifest).read_bytes() != parent_raw
            or _regular(target_manifest).read_bytes() != target_raw
        ):
            raise SourceError("Manifest changed during delta capture")
        _load_delta(
            staged, sha256_file(staged), _digest(parent_raw), _digest(target_raw)
        )
        _publish_file(staged, output)
    finally:
        staged.unlink(missing_ok=True)
    return {
        "status": "DELTA_PACKED",
        "delta_sha256": sha256_file(output),
        "delta_bytes": output.stat().st_size,
        "parent": descriptor["parent"],
        "target": descriptor["target"],
        "changed_or_new_count": len(changed),
        "removed_count": len(removed),
        "sdk_qualified": False,
    }


def _load_delta(archive, expected_delta, expected_parent, expected_target):
    if sha256_file(_regular(archive)) != _hash(expected_delta):
        raise SourceError("Delta archive hash mismatch")
    stream, members = _members(archive)
    with stream:
        if not METADATA <= members.keys():
            raise SourceError("Missing delta metadata")
        raw = {}
        for name in METADATA:
            if members[name].size > MAX_JSON_BYTES:
                raise SourceError("Delta metadata size limit exceeded")
            raw[name] = stream.extractfile(members[name]).read()
        if _digest(raw["parent.manifest.json"]) != _hash(expected_parent):
            raise SourceError("Parent manifest identity mismatch")
        if _digest(raw["target.manifest.json"]) != _hash(expected_target):
            raise SourceError("Target manifest identity mismatch")
        parent, target = (
            _manifest(raw["parent.manifest.json"]),
            _manifest(raw["target.manifest.json"]),
        )
        description = _json(raw["delta.json"])
        if not isinstance(description, dict) or description.get("format") != FORMAT:
            raise SourceError("Unsupported delta format")
        if len(_safe_relative(description.get("archive_root")).parts) != 1:
            raise SourceError("Invalid archive root")
        for label, files in (("parent", parent), ("target", target)):
            identity = description.get(label)
            if (
                not isinstance(identity, dict)
                or type(identity.get("file_count")) is not int
                or identity
                != _identity(
                    _hash(identity.get("full_archive_sha256")),
                    raw[label + ".manifest.json"],
                    files,
                )
            ):
                raise SourceError(f"Invalid {label} identity")
        changed, removed = _changes(parent, target)
        if (
            description.get("changed_or_new") != changed
            or description.get("removed") != removed
        ):
            raise SourceError("Delta changes/removals are not exact")
        if description.get("producer_full_archives_verified") is not True:
            raise SourceError("Missing producer full-archive validation record")
        expected = METADATA | {"payload/" + name for name in changed}
        if members.keys() != expected:
            raise SourceError("Delta payload file set is not exact")
        for name in changed:
            if _read_member(stream, members["payload/" + name]) != target[name]:
                raise SourceError(f"Delta payload content mismatch: {name}")
    return description, parent, target, raw["target.manifest.json"]


def _new_output(output, parent=None):
    output = _no_symlink(output)
    if output.exists():
        raise SourceError(f"Refusing to overwrite output: {output}")
    if parent is not None:
        parent = _no_symlink(parent)
        if output.is_relative_to(parent) or parent.is_relative_to(output):
            raise SourceError("Output and parent source must not overlap")
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def _publish_source(staged, output, files, report, manifest_raw):
    # Reserve a new container exclusively. source/ is moved only after full
    # validation; report.json is the final completion marker. A crash or error
    # never yields a VERIFIED report for a partial source tree or overwrites an
    # existing container. A failed container, if created, is retained for audit.
    output.mkdir()
    os.rename(staged, output / "source")
    verify_tree(output / "source", files)
    with (output / "manifest.json").open("xb") as stream:
        stream.write(manifest_raw)
    report["source_root"] = str(output / "source")
    report["sdk_qualified"] = False
    with (output / "report.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return report


def apply_delta(
    archive,
    parent_root,
    output,
    *,
    expected_delta_sha256,
    expected_parent_manifest_sha256,
    expected_target_manifest_sha256,
):
    """Reconstruct a fresh full tree; never mutate or hard-link the parent."""
    parent_root = _no_symlink(parent_root)
    output = _new_output(output, parent_root)
    description, parent, target, target_raw = _load_delta(
        archive,
        expected_delta_sha256,
        expected_parent_manifest_sha256,
        expected_target_manifest_sha256,
    )
    verify_tree(parent_root, parent)
    changed = set(description["changed_or_new"])
    with tempfile.TemporaryDirectory(prefix=".delta-stage-", dir=output.parent) as temp:
        staged = Path(temp) / "source"
        staged.mkdir()
        for name in sorted(target.keys() - changed):
            source = _regular(parent_root / name)
            destination = staged / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination, follow_symlinks=False)
        stream, members = _members(archive)
        with stream:
            for name in sorted(changed):
                if (
                    _read_member(stream, members["payload/" + name], staged / name)
                    != target[name]
                ):
                    raise SourceError(f"Payload changed while applying: {name}")
        verify_tree(staged, target)
        verify_tree(parent_root, parent)
        if sha256_file(archive) != expected_delta_sha256:
            raise SourceError("Delta archive changed while applying")
        return _publish_source(
            staged,
            output,
            target,
            {
                "status": "EXACT_SOURCE_TREE_VERIFIED",
                "scope": "complete path and file-byte identity; no build qualification",
                "provenance": "verified parent tree + verified delta + complete target manifest",
                "delta_sha256": expected_delta_sha256,
                "parent": description["parent"],
                "target": description["target"],
                "changed_or_new_count": len(changed),
                "removed_count": len(description["removed"]),
                "parent_tree_verified_before_and_after": True,
                "remote_full_archive_bytes_verified": False,
                "full_archive_identity_origin": "producer-verified local archives; not transferred or reconstructed by apply",
            },
            target_raw,
        )


def restore_snapshot(
    archive,
    manifest,
    output,
    *,
    expected_archive_sha256,
    expected_manifest_sha256,
    archive_root="InfiniOps-next",
):
    """Restore a complete archive to a new container without overwriting state."""
    output = _new_output(output)
    raw, files = _manifest_input(manifest)
    if _digest(raw) != _hash(expected_manifest_sha256):
        raise SourceError("Restore manifest identity mismatch")
    if sha256_file(_regular(archive)) != _hash(expected_archive_sha256):
        raise SourceError("Restore archive identity mismatch")
    with tempfile.TemporaryDirectory(
        prefix=".restore-stage-", dir=output.parent
    ) as temp:
        staged = Path(temp) / "source"
        staged.mkdir()
        _full_archive(archive, files, archive_root, staged)
        verify_tree(staged, files)
        if (
            sha256_file(archive) != expected_archive_sha256
            or _regular(manifest).read_bytes() != raw
        ):
            raise SourceError("Restore inputs changed during extraction")
        return _publish_source(
            staged,
            output,
            files,
            {
                "status": "EXACT_SOURCE_TREE_VERIFIED",
                "scope": "complete path and file-byte identity; no build qualification",
                "provenance": "verified complete archive and manifest",
                "target": _identity(expected_archive_sha256, raw, files),
                "remote_full_archive_bytes_verified": True,
            },
            raw,
        )


def check_snapshot(source_root, manifest, *, expected_manifest_sha256):
    """Recheck the complete published tree immediately before a build."""
    raw, files = _manifest_input(manifest)
    if _digest(raw) != _hash(expected_manifest_sha256):
        raise SourceError("Check manifest identity mismatch")
    verify_tree(source_root, files)
    if _regular(manifest).read_bytes() != raw:
        raise SourceError("Check manifest changed during verification")
    return {
        "status": "EXACT_SOURCE_TREE_VERIFIED",
        "scope": "complete path and file-byte identity; no build qualification",
        "source_root": str(_no_symlink(source_root)),
        "manifest_sha256": expected_manifest_sha256,
        "file_set_sha256": manifest_digest(files),
        "file_count": len(files),
        "sdk_qualified": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    pack = sub.add_parser(
        "pack", help="Verify two local full snapshots and pack their exact delta"
    )
    for name in (
        "parent-archive",
        "parent-manifest",
        "target-archive",
        "target-manifest",
        "output",
    ):
        pack.add_argument("--" + name, type=Path, required=True)
    pack.add_argument("--archive-root", default="InfiniOps-next")
    apply = sub.add_parser(
        "apply", help="Build a fresh full tree from an exact verified parent"
    )
    for name in ("archive", "parent-root", "output"):
        apply.add_argument("--" + name, type=Path, required=True)
    for name in (
        "expected-delta-sha256",
        "expected-parent-manifest-sha256",
        "expected-target-manifest-sha256",
    ):
        apply.add_argument("--" + name, required=True)
    restore = sub.add_parser(
        "restore", help="Restore a full snapshot to a fresh container"
    )
    for name in ("archive", "manifest", "output"):
        restore.add_argument("--" + name, type=Path, required=True)
    for name in ("expected-archive-sha256", "expected-manifest-sha256"):
        restore.add_argument("--" + name, required=True)
    restore.add_argument("--archive-root", default="InfiniOps-next")
    check = sub.add_parser(
        "check", help="Recheck the complete source tree before building"
    )
    check.add_argument("--source-root", type=Path, required=True)
    check.add_argument("--manifest", type=Path, required=True)
    check.add_argument("--expected-manifest-sha256", required=True)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        result = {
            "pack": pack_delta,
            "apply": apply_delta,
            "restore": restore_snapshot,
            "check": check_snapshot,
        }[command](**args)
    except (ValueError, OSError, tarfile.TarError) as error:
        print(
            json.dumps(
                {"status": "FAILED", "error": str(error), "sdk_qualified": False}
            ),
            file=sys.stderr,
        )
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
