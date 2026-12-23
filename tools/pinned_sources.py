"""Immutable source-stack acquisition and verification (Python standard library)."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tarfile
import tempfile
import urllib.request


PROJECTS = {
    "InfiniLM": {
        "repository": "InfiniTensor/InfiniLM",
        "revision": "1b005e15ad3a0f965935a645d46f3b69abe12314",
    },
    "InfiniCore": {
        "repository": "InfiniTensor/InfiniCore",
        "revision": "2b4f2f20584a69b074f62a455e3de7368e3446c2",
    },
    "InfiniOps": {
        "repository": "InfiniTensor/InfiniOps",
        "revision": "1ca4777610d77e9063fffdb975ab35da8466104d",
    },
    "InfiniRT": {
        "repository": "InfiniTensor/InfiniRT",
        "revision": "cd1d48258f0a6b8d9f66111d5d6cb1664205e78d",
    },
    "InfiniCCL": {
        "repository": "InfiniTensor/InfiniCCL",
        "revision": "51cc9db31d58aac21643d72f0f77cf5c9ecfaee5",
    },
}
FORMAT_VERSION = 1
MAX_ARCHIVE_BYTES = 512 * 1024 * 1024
MAX_EXPANDED_BYTES = 2 * 1024 * 1024 * 1024
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


class SourceError(ValueError):
    """Source provenance or filesystem integrity could not be established."""


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise SourceError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _safe_relative(value):
    if (
        not isinstance(value, str)
        or not value
        or any(c in value for c in ("\\", ":", "\x00"))
    ):
        raise SourceError(f"Unsafe relative path: {value!r}")
    if value.startswith("/") or any(p in ("", ".", "..") for p in value.split("/")):
        raise SourceError(f"Unsafe relative path: {value!r}")
    for part in value.split("/"):
        if part.endswith((".", " ")) or re.fullmatch(
            r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", part, re.I
        ):
            raise SourceError(f"Non-portable relative path: {value!r}")
    return PurePosixPath(value)


def _no_symlink(path):
    path = Path(path).absolute()
    for part in (path, *path.parents):
        if part.is_symlink() or (hasattr(part, "is_junction") and part.is_junction()):
            raise SourceError(f"Symlink/junction is not allowed: {part}")
    return path


def sha256_file(path):
    path = _no_symlink(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_digest(files):
    encoded = json.dumps(
        files, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def tree_manifest(root):
    root = _no_symlink(root)
    if not root.is_dir():
        raise SourceError(f"Missing source directory: {root}")
    files, casefolded = {}, set()
    for directory, dirs, names in os.walk(root, followlinks=False):
        for name in dirs + names:
            entry = _no_symlink(Path(directory) / name)
            relative = entry.relative_to(root).as_posix()
            _safe_relative(relative)
            if relative.casefold() in casefolded:
                raise SourceError(f"Case-colliding source path: {relative}")
            casefolded.add(relative.casefold())
        for name in names:
            path = Path(directory) / name
            if not path.is_file():
                raise SourceError(f"Non-regular source entry: {path}")
            relative = path.relative_to(root).as_posix()
            _safe_relative(relative)
            files[relative] = sha256_file(path)
    if not files:
        raise SourceError(f"Empty source tree: {root}")
    return dict(sorted(files.items()))


def archive_filename(name, project):
    _safe_relative(name)
    return f"{name}-{project['revision']}.tar.gz"


def _archive_manifest(archive, project, destination=None):
    archive = _no_symlink(archive)
    expected_root = project["repository"].split("/")[-1] + "-" + project["revision"]
    files, seen, casefolded = {}, set(), set()
    expanded = 0
    with tarfile.open(archive, "r:gz") as source:
        for entry in source:
            name = entry.name.rstrip("/")
            parts = _safe_relative(name).parts
            if parts[0] != expected_root:
                raise SourceError(f"Archive root mismatch: {entry.name}")
            if entry.issym() or entry.islnk() or not (entry.isdir() or entry.isfile()):
                raise SourceError(f"Unsupported archive entry: {entry.name}")
            if len(parts) == 1:
                if not entry.isdir():
                    raise SourceError("Archive root is not a directory")
                continue
            relative = "/".join(parts[1:])
            if relative in seen or relative.casefold() in casefolded:
                raise SourceError(f"Duplicate/case-colliding archive path: {relative}")
            seen.add(relative)
            casefolded.add(relative.casefold())
            target = (
                Path(destination).joinpath(*parts[1:])
                if destination is not None
                else None
            )
            if entry.isdir():
                if target is not None:
                    target.mkdir(parents=True, exist_ok=True)
                continue
            expanded += entry.size
            if entry.size < 0 or expanded > MAX_EXPANDED_BYTES:
                raise SourceError("Archive exceeds expanded size limit")
            digest = hashlib.sha256()
            count = 0
            with source.extractfile(entry) as content:
                output = None
                try:
                    if target is not None:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        output = target.open("xb")
                    for chunk in iter(lambda: content.read(1024 * 1024), b""):
                        count += len(chunk)
                        digest.update(chunk)
                        if output is not None:
                            output.write(chunk)
                finally:
                    if output is not None:
                        output.close()
            if count != entry.size:
                raise SourceError(f"Truncated archive member: {relative}")
            if target is not None:
                target.chmod(0o755 if entry.mode & 0o111 else 0o644)
            files[relative] = digest.hexdigest()
    if not files:
        raise SourceError("Empty source archive")
    return dict(sorted(files.items()))


def _publish_file(staged, target):
    """A same-filesystem hard link publishes complete bytes without replacing a file."""
    target = _no_symlink(target)
    try:
        os.link(staged, target)
    except FileExistsError as error:
        raise SourceError(f"Refusing to overwrite: {target}") from error


def write_json_new(target, value):
    target = _no_symlink(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".source-json-", dir=target.parent) as temp:
        staged = Path(temp) / "complete.json"
        with staged.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        _publish_file(staged, target)


def lock_sources(source_root, archive_root, lock_path, *, projects=None):
    """Create a lock only after actual archive contents match every source snapshot."""
    projects = PROJECTS if projects is None else projects
    source_root, archive_root = _no_symlink(source_root), _no_symlink(archive_root)
    lock_path = _no_symlink(lock_path)
    if lock_path.exists():
        raise SourceError(f"Refusing to overwrite: {lock_path}")
    records = {}
    for name, project in projects.items():
        archive = archive_root / archive_filename(name, project)
        expected = _archive_manifest(archive, project)
        actual = tree_manifest(source_root / name)
        if actual != expected:
            raise SourceError(f"Source tree does not match archive: {name}")
        records[name] = {
            **project,
            "archive_filename": archive.name,
            "archive_sha256": sha256_file(archive),
            "source_manifest_sha256": manifest_digest(actual),
            "files": actual,
        }
    result = {
        "format_version": FORMAT_VERSION,
        "kind": "infiniops-source-stack",
        "projects": records,
    }
    write_json_new(lock_path, result)
    return result


def read_lock(lock_path, *, projects=None):
    projects = PROJECTS if projects is None else projects
    with _no_symlink(lock_path).open(encoding="utf-8") as stream:
        lock = json.load(stream, object_pairs_hook=_pairs)
    if (
        not isinstance(lock, dict)
        or type(lock.get("format_version")) is not int
        or lock.get("format_version") != FORMAT_VERSION
        or lock.get("kind") != "infiniops-source-stack"
        or not isinstance(lock.get("projects"), dict)
        or set(lock["projects"]) != set(projects)
    ):
        raise SourceError("Unsupported source lock or missing/unknown project")
    for name, project in projects.items():
        record = lock["projects"][name]
        if not isinstance(record, dict) or any(
            record.get(k) != v for k, v in project.items()
        ):
            raise SourceError(f"Pinned source identity mismatch: {name}")
        if record.get("archive_filename") != archive_filename(name, project):
            raise SourceError(f"Archive filename mismatch: {name}")
        files = record.get("files")
        if not isinstance(files, dict) or not files:
            raise SourceError(f"Missing file manifest: {name}")
        for path, digest in files.items():
            _safe_relative(path)
            if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
                raise SourceError(f"Invalid file hash: {name}/{path}")
        for key in ("archive_sha256", "source_manifest_sha256"):
            if not isinstance(record.get(key), str) or not _SHA256.fullmatch(
                record[key]
            ):
                raise SourceError(f"Invalid {key}: {name}")
        if manifest_digest(files) != record["source_manifest_sha256"]:
            raise SourceError(f"Manifest digest mismatch: {name}")
    return lock


def check_sources(source_root, lock_path, *, archive_root=None, projects=None):
    """Offline check. Any source file addition/removal/change is a hard mismatch."""
    lock = read_lock(lock_path, projects=projects)
    source_root = _no_symlink(source_root)
    changes = {}
    for name, record in lock["projects"].items():
        actual = tree_manifest(source_root / name)
        expected = record["files"]
        delta = {
            "added": sorted(actual.keys() - expected.keys()),
            "removed": sorted(expected.keys() - actual.keys()),
            "changed": sorted(
                p for p in actual.keys() & expected.keys() if actual[p] != expected[p]
            ),
        }
        if any(delta.values()):
            changes[name] = delta
        if archive_root is not None:
            archive = _no_symlink(archive_root) / record["archive_filename"]
            if sha256_file(archive) != record["archive_sha256"]:
                raise SourceError(f"Archive hash mismatch: {name}")
    return {
        "status": "mismatch" if changes else "verified",
        "scope": "source-integrity-only",
        "projects": sorted(lock["projects"]),
        "changes": changes,
    }


@contextmanager
def _exclusive(path):
    path = _no_symlink(path)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise SourceError(
            f"Another acquisition owns {path}; do not remove an active lock"
        ) from error
    try:
        os.close(fd)
        yield
    finally:
        path.unlink()


def fetch_sources(
    cache_root, lock_path, source_root=None, *, projects=None, offline=False
):
    """Fetch pinned codeload archives against an existing frozen source lock.

    Existing archives/snapshots are never overwritten. Hashes are verified before
    extraction. Initial lock capture is a separate, explicit maintenance operation.
    """
    projects = PROJECTS if projects is None else projects
    lock_path = _no_symlink(lock_path)
    if not lock_path.is_file():
        raise SourceError(
            f"Missing frozen source lock; fetch cannot capture a new baseline: {lock_path}"
        )
    known = read_lock(lock_path, projects=projects)
    cache_root = _no_symlink(cache_root)
    archive_root = cache_root / "archives"
    source_root = _no_symlink(
        source_root if source_root is not None else cache_root / "sources"
    )
    archive_root.mkdir(parents=True, exist_ok=True)
    source_root.mkdir(parents=True, exist_ok=True)
    for name, project in projects.items():
        archive = archive_root / archive_filename(name, project)
        target = source_root / name
        with _exclusive(archive_root / f".{name}.fetch.lock"):
            if not archive.exists():
                if offline:
                    raise SourceError(f"Archive is unavailable offline: {archive}")
                with tempfile.TemporaryDirectory(
                    prefix=".download-", dir=archive_root
                ) as temp:
                    staged = Path(temp) / "archive.tar.gz"
                    url = f"https://codeload.github.com/{project['repository']}/tar.gz/{project['revision']}"
                    request = urllib.request.Request(
                        url, headers={"User-Agent": "InfiniOps-conformance/1"}
                    )
                    with (
                        urllib.request.urlopen(request, timeout=120) as response,
                        staged.open("xb") as output,
                    ):
                        count = 0
                        for chunk in iter(lambda: response.read(1024 * 1024), b""):
                            count += len(chunk)
                            if count > MAX_ARCHIVE_BYTES:
                                raise SourceError("Archive download exceeds size limit")
                            output.write(chunk)
                    if sha256_file(staged) != known["projects"][name]["archive_sha256"]:
                        raise SourceError(f"Downloaded archive hash mismatch: {name}")
                    _archive_manifest(staged, project)
                    _publish_file(staged, archive)
            if sha256_file(archive) != known["projects"][name]["archive_sha256"]:
                raise SourceError(f"Cached archive hash mismatch: {name}")
            expected = _archive_manifest(archive, project)
            if target.exists():
                if tree_manifest(target) != expected:
                    raise SourceError(
                        f"Existing snapshot differs; refusing overwrite: {target}"
                    )
            else:
                with tempfile.TemporaryDirectory(
                    prefix=f".{name}-", dir=source_root
                ) as temp:
                    staged = Path(temp) / "snapshot"
                    staged.mkdir()
                    _archive_manifest(archive, project, staged)
                    if target.exists():
                        raise SourceError(f"Refusing to overwrite: {target}")
                    os.rename(staged, target)
    result = check_sources(
        source_root, lock_path, archive_root=archive_root, projects=projects
    )
    if result["status"] != "verified":
        raise SourceError(f"Source verification failed: {result['changes']}")
    return result
