#!/usr/bin/env python3
"""Acquire fixed official legacy CUDA SDK inputs into a new isolated directory.

This maintenance command prepares source/wheel artifacts; it does not build or
qualify an SDK. All downloaded bytes must match the pinned Ops documentation.
"""

import argparse
import base64
import csv
from email.parser import Parser
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile

VERIFICATION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VERIFICATION))
from conformance.sources import (  # noqa: E402
    SourceError,
    _no_symlink,
    _safe_relative,
    manifest_digest,
    sha256_file,
    tree_manifest,
    write_json_new,
)

FIXED = {
    "nlohmann_json": {
        "filename": "json-3.12.0.tar.xz",
        "archive_root": "json",
        "url": "https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz",
        "sha256": "42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa",
    },
    "cutlass": {
        "repository": "NVIDIA/cutlass",
        "revision": "087c84df83d254b5fb295a7a408f1a1d554085cf",
        "sha256": "99340f7a8c87f5295b91aecf8295df6693ad954807672c3869a7fb3d0084f709",
    },
    "flash_attention": {
        "repository": "Dao-AILab/flash-attention",
        "revision": "060c9188beec3a8b62b33a3bfa6d5d2d44975fab",
        "sha256": "64391cfec73fc5a25932b2c0c2fb3b4d9f97af001164e5220af21049fc17e04e",
    },
    "flash_attention_cutlass": {
        "repository": "NVIDIA/cutlass",
        "revision": "dc4817921edda44a549197ff3a9dcf5df0636e7b",
        "sha256": "f2a3a9df5e6f010c8b02716aa2644a6f071827fafa606fac5f5241cab6a1ab56",
    },
    "marlin": {
        "repository": "vllm-project/vllm",
        "revision": "ffc4f08c8ee130d4ea6347c1bf31ffd4f8af28ab",
        "sha256": "d8f3d663347dff35ea8123d3eb570f67d2dd6c4258ee8b8a8ec2996c42ada678",
    },
    "sampling": {
        "filename": "flashinfer_jit_cache-0.6.7+cu128-cp39-abi3-manylinux_2_28_x86_64.whl",
        "url": "https://github.com/flashinfer-ai/flashinfer/releases/download/v0.6.7/flashinfer_jit_cache-0.6.7%2Bcu128-cp39-abi3-manylinux_2_28_x86_64.whl",
        "sha256": "40139f1aab5435d9cb5ac0261883bf26740ba26680a9e2c9d7703168a6b4648d",
    },
    "tvm_ffi": {
        "filename": "apache_tvm_ffi-0.1.10-cp312-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
        "url": "https://files.pythonhosted.org/packages/50/6f/23740f06829030704e6f8f1f7093a06b7a68f904baa40053a5f594705bae/apache_tvm_ffi-0.1.10-cp312-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
        "sha256": "73d478395a8625dd92fde7b7fd92b4719f18f480b78336e422cb66cc7985213d",
    },
}
LIMIT = 12 * 1024**3
NCCL_VERSION = "2.27.3-1+cuda12.9"


def acquire(record, cache, offline=False):
    filename = record.get("filename", record.get("revision", "") + ".tar.gz")
    path = cache / filename
    url = (
        record.get("url")
        or f"https://codeload.github.com/{record['repository']}/tar.gz/{record['revision']}"
    )
    if not path.exists():
        if offline:
            raise ValueError(f"Missing offline archive: {path}")
        with tempfile.TemporaryDirectory(prefix=".download-", dir=cache) as tmp:
            staged = Path(tmp) / "archive"
            request = urllib.request.Request(
                url, headers={"User-Agent": "InfiniOps-fixed-baseline-inputs/1"}
            )
            count = 0
            with (
                urllib.request.urlopen(request, timeout=120) as response,
                staged.open("xb") as out,
            ):
                for chunk in iter(lambda: response.read(4 * 1024 * 1024), b""):
                    count += len(chunk)
                    if count > LIMIT:
                        raise ValueError("Archive exceeds input size limit")
                    out.write(chunk)
            if sha256_file(staged) != record["sha256"]:
                raise ValueError(f"Official archive SHA256 mismatch: {filename}")
            os.link(staged, path)
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"Cached archive SHA256 mismatch: {filename}")
    return path, {
        **record,
        "url": url,
        "filename": filename,
        "size_in_bytes": path.stat().st_size,
    }


def _checked_names(names):
    seen = set()
    for name in names:
        _safe_relative(name.rstrip("/"))
        folded = name.rstrip("/").casefold()
        if folded in seen:
            raise ValueError(f"Duplicate/case-colliding archive entry: {name}")
        seen.add(folded)


def extract_tar(archive, destination, record):
    """Materialize internal file links only after validating the entire member map."""
    expected_root = (
        record["archive_root"]
        if "archive_root" in record
        else record["repository"].split("/")[-1] + "-" + record["revision"]
    )
    with tarfile.open(archive, "r:*") as source:
        members = source.getmembers()
        _checked_names([m.name for m in members])
        indexed = {m.name.rstrip("/"): m for m in members}
        total = 0
        for member in members:
            parts = PurePosixPath(member.name).parts
            if parts[0] != expected_root or not (
                member.isfile() or member.isdir() or member.issym() or member.islnk()
            ):
                raise ValueError(f"Unexpected archive member: {member.name}")
            total += member.size
            if total > LIMIT:
                raise ValueError("Expanded archive exceeds size limit")

        def regular(member, visited=None):
            visited = set() if visited is None else visited
            if member.name in visited:
                raise ValueError("Cyclic source link")
            visited.add(member.name)
            if member.isfile():
                return member
            if not (member.issym() or member.islnk()):
                raise ValueError("Source link must point to a regular file")
            link = PurePosixPath(member.linkname)
            if link.is_absolute() or "\\" in member.linkname:
                raise ValueError("External source link")
            raw = link if member.islnk() else PurePosixPath(member.name).parent / link
            parts = []
            for part in raw.parts:
                if part == "..":
                    if len(parts) <= 1:
                        raise ValueError("Source link escapes archive root")
                    parts.pop()
                elif part != ".":
                    parts.append(part)
            target = "/".join(parts)
            if not parts or parts[0] != expected_root or target not in indexed:
                raise ValueError("Unresolved source link")
            return regular(indexed[target], visited)

        resolved = {m.name: regular(m) for m in members if not m.isdir()}
        for member in members:
            relative = PurePosixPath(member.name).parts[1:]
            if not relative:
                continue
            target = destination.joinpath(*relative)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with (
                    source.extractfile(resolved[member.name]) as inp,
                    target.open("xb") as out,
                ):
                    shutil.copyfileobj(inp, out)
                target.chmod(0o755 if resolved[member.name].mode & 0o111 else 0o644)


def extract_wheel(archive, destination):
    with zipfile.ZipFile(archive) as source:
        _checked_names(source.namelist())
        if sum(m.file_size for m in source.infolist()) > LIMIT:
            raise ValueError("Expanded wheel exceeds size limit")
        for member in source.infolist():
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError("Wheel symlink is unsupported")
        for member in source.infolist():
            target = destination.joinpath(*PurePosixPath(member.filename).parts)
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.open(member) as inp, target.open("xb") as out:
                    shutil.copyfileobj(inp, out)


def _nccl_verification_exclusions(returncode, output):
    """Only the unused static archive may be absent from this dynamic deployment."""
    missing_static = "missing     /usr/lib/x86_64-linux-gnu/libnccl_static.a"
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if returncode or any(line != missing_static for line in lines):
        raise ValueError("NCCL installed files differ from their dpkg metadata")
    return (
        [
            {
                "path": "/usr/lib/x86_64-linux-gnu/libnccl_static.a",
                "status": "missing-unused-static-library",
                "staged": False,
            }
        ]
        if lines
        else []
    )


def stage_nccl(destination):
    packages = subprocess.run(
        ["dpkg-query", "-W", "-f=${Package} ${Version}\n", "libnccl-dev", "libnccl2"],
        check=True,
        text=True,
        capture_output=True,
    ).stdout
    if set(packages.splitlines()) != {
        "libnccl-dev " + NCCL_VERSION,
        "libnccl2 " + NCCL_VERSION,
    }:
        raise ValueError(
            f"NCCL installed package identity differs from the reviewed deployment: {packages}"
        )
    verify = subprocess.run(
        ["dpkg", "-V", "libnccl-dev", "libnccl2"], text=True, capture_output=True
    )
    exclusions = _nccl_verification_exclusions(verify.returncode, verify.stdout)
    sources = {
        "include/nccl.h": Path("/usr/include/nccl.h"),
        "lib/libnccl.so": Path("/usr/lib/x86_64-linux-gnu/libnccl.so").resolve(
            strict=True
        ),
    }
    for package in ("libnccl-dev", "libnccl2"):
        copyright = Path("/usr/share/doc") / package / "copyright"
        if copyright.is_file():
            sources[f"licenses/{package}.copyright"] = copyright
    installed_md5 = {}
    for package in ("libnccl-dev", "libnccl2"):
        for line in (
            (Path("/var/lib/dpkg/info") / (package + ".md5sums"))
            .read_text()
            .splitlines()
        ):
            digest, relative = line.split(maxsplit=1)
            installed_md5["/" + relative] = digest
    for path in sources.values():
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "md5").hexdigest()
        if installed_md5.get(str(path)) != actual:
            raise ValueError(
                f"NCCL consumed file does not match package metadata: {path}"
            )
    for relative, path in sources.items():
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    return {
        "source": "installed Debian package subset; consumed files match dpkg metadata",
        "packages": packages.splitlines(),
        "excluded_package_files": exclusions,
        "complete_debian_package_verified": not exclusions,
        "files": {
            relative: {"source": str(path), "sha256": sha256_file(path)}
            for relative, path in sources.items()
        },
        "qualification": "deployment-input-only; no communication test",
    }


def stage_installed_package(site, destination, name):
    """Verify deployed RECORD bytes and pinned runtime binary, without claiming wheel provenance."""
    from conformance.baseline_build import LIBRARY_PATHS, LIBRARY_SHA256

    site = _no_symlink(site).resolve()
    distribution, package, version = (
        ("flashinfer_jit_cache", "flashinfer_jit_cache", "0.6.7+cu128")
        if name == "sampling"
        else ("apache_tvm_ffi", "tvm_ffi", "0.1.10")
    )
    metadata = site / (distribution + "-" + version + ".dist-info")
    record_path = metadata / "RECORD"
    fields = Parser().parsestr((metadata / "METADATA").read_text(encoding="utf-8"))
    if (
        fields.get("Name", "").replace("-", "_") != distribution
        or fields.get("Version") != version
    ):
        raise ValueError("Deployed package metadata does not match fixed runtime input")
    source_files = {
        **{package + "/" + p: d for p, d in tree_manifest(site / package).items()},
        **{metadata.name + "/" + p: d for p, d in tree_manifest(metadata).items()},
    }
    recorded, unhashed, external_scripts = set(), [], []
    environment_root = site.parents[2]
    with record_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    for relative, digest, size in rows:
        path = (site / relative).resolve()
        if not path.is_relative_to(environment_root):
            raise ValueError("RECORD points outside the deployed virtual environment")
        if not path.is_relative_to(site) and not path.exists():
            external_scripts.append(
                {
                    "path": relative,
                    "status": "missing-external-console-script-not-consumed",
                    "staged": False,
                    "record_hash_verified": False,
                }
            )
            continue
        _no_symlink(path)
        if not path.is_file():
            raise ValueError("RECORD entry is not a regular file")
        if digest:
            algorithm, encoded = digest.split("=", 1)
            if (
                algorithm != "sha256"
                or sha256_file(path)
                != base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)).hex()
            ):
                raise ValueError(f"Deployed RECORD hash mismatch: {relative}")
            if path.stat().st_size != int(size):
                raise ValueError(f"Deployed RECORD size mismatch: {relative}")
        elif path != record_path and not (
            path.suffix == ".pyc" and "__pycache__" in path.parts
        ):
            raise ValueError(f"Unhashed deployed package content: {relative}")
        else:
            unhashed.append(relative)
        if path.is_relative_to(site):
            recorded.add(path.relative_to(site).as_posix())
        else:
            external_scripts.append(
                {"path": relative, "sha256": sha256_file(path), "staged": False}
            )
    if set(source_files) - recorded:
        raise ValueError("Unrecorded files in deployed package directories")
    binary = site / LIBRARY_PATHS[name]
    if sha256_file(binary) != LIBRARY_SHA256[name]:
        raise ValueError(
            "Deployed runtime library does not match pinned Ops documentation"
        )
    if not destination.exists():
        destination.mkdir()
        for source in (site / package, metadata):
            shutil.copytree(source, destination / source.name)
    if tree_manifest(destination) != source_files:
        raise ValueError("Deployed package changed during verified copy")
    return {
        "source": "deployed-fixed-binary-tree",
        "installed_site": str(site),
        "version": version,
        "runtime_sha256": LIBRARY_SHA256[name],
        "record_sha256": sha256_file(record_path),
        "record_verified_native_entries": len(recorded),
        "unhashed_record_entries": unhashed,
        "verified_external_scripts_not_required_for_native_build": external_scripts,
        "archive_sha256_verified": False,
        "original_wheel_archive": "not-acquired-by-this-reuse-path",
    }


def prepare(root, offline=False, installed_packages=None):
    root = _no_symlink(root)
    root.mkdir(parents=True, exist_ok=True)
    cache = root / "archives"
    cache.mkdir(exist_ok=True)
    artifacts = root / "artifacts"
    artifacts.mkdir(exist_ok=True)
    if (root / "artifacts.lock.json").exists():
        raise ValueError("Refusing to replace a frozen artifact lock")
    provenance = {
        "format_version": 1,
        "scope": "legacy SDK dependency preparation only",
        "sdk_qualified": False,
        "pinned_ops_revision": "1ca4777610d77e9063fffdb975ab35da8466104d",
        "inputs": {},
    }
    for name, record in FIXED.items():
        print(f"Acquiring fixed {name}", flush=True)
        if installed_packages is not None and name in ("sampling", "tvm_ffi"):
            provenance["inputs"][name] = stage_installed_package(
                installed_packages, artifacts / name, name
            )
            print(f"Prepared {name} from verified deployed package", flush=True)
            continue
        archive, evidence = acquire(record, cache, offline)
        target = artifacts / name
        receipt = root / (name + ".prepared.json")
        if target.exists():
            if not receipt.is_file():
                raise ValueError(
                    f"Refusing to reuse an unverified extracted tree: {target}"
                )
            previous = json.loads(receipt.read_text(encoding="utf-8"))
            if previous != {
                "archive_sha256": record["sha256"],
                "files": tree_manifest(target),
            }:
                raise ValueError(f"Previously prepared artifact changed: {name}")
        else:
            with tempfile.TemporaryDirectory(prefix=".extract-", dir=artifacts) as temp:
                staged = Path(temp) / "tree"
                staged.mkdir()
                (
                    extract_tar(archive, staged, record)
                    if "revision" in record or "archive_root" in record
                    else extract_wheel(archive, staged)
                )
                files = tree_manifest(staged)
                os.rename(staged, target)
                write_json_new(
                    receipt, {"archive_sha256": record["sha256"], "files": files}
                )
        provenance["inputs"][name] = evidence
        print(f"Prepared {name}", flush=True)
    nccl = artifacts / "nccl"
    with tempfile.TemporaryDirectory(prefix=".nccl-", dir=root) as temp:
        staged = Path(temp) / "tree"
        staged.mkdir()
        provenance["inputs"]["nccl"] = stage_nccl(staged)
        if nccl.exists():
            # An older failed preparation may have left an empty destination.
            if not any(nccl.iterdir()):
                nccl.rmdir()
            elif tree_manifest(nccl) != tree_manifest(staged):
                raise ValueError(
                    "Previously staged NCCL content differs from verified deployment"
                )
        if not nccl.exists():
            os.rename(staged, nccl)
    components = {}
    for path in sorted(artifacts.iterdir()):
        files = tree_manifest(path)
        components[path.name] = {
            "path": path.name,
            "files": files,
            "manifest_sha256": manifest_digest(files),
        }
    lock = root / "artifacts.lock.json"
    write_json_new(lock, {"schema_version": 1, "components": components})
    provenance["artifact_manifest_sha256"] = sha256_file(lock)
    write_json_new(root / "provenance.json", provenance)
    print(
        json.dumps(
            {"status": "PREPARED", "manifest": str(lock), "sdk_qualified": False}
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--installed-packages",
        type=Path,
        help="Reuse fixed deployed sampling/TVM packages after full RECORD and binary verification",
    )
    args = parser.parse_args()
    try:
        prepare(args.root, args.offline, args.installed_packages)
    except (OSError, ValueError, SourceError, subprocess.SubprocessError) as error:
        print(
            json.dumps(
                {"status": "FAILED", "sdk_qualified": False, "error": str(error)}
            ),
            file=sys.stderr,
        )
        raise SystemExit(1)
