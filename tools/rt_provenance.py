"""Verify source/header identity; binary hashes alone do not prove origin."""

import hashlib
import json
from pathlib import Path
import sys

REQUIRED_REVISION = "cd1d48258f0a6b8d9f66111d5d6cb1664205e78d"
REQUIRED_MANIFEST = "05e2c8774d11850cb8726238955c921c981f2735e1f7f564ddd814bf429e1a96"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_hashes(root):
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"missing directory: {root}")
    result = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"symlink is not a frozen source/header: {path}")
        if path.is_file():
            result[path.relative_to(root).as_posix()] = sha256(path)
    return result


def verify_source(source, manifest):
    lock = json.loads(Path(manifest).read_text(encoding="utf-8"))
    record = lock["projects"]["InfiniRT"]
    if (
        record["revision"] != REQUIRED_REVISION
        or record["repository"] != "InfiniTensor/InfiniRT"
    ):
        raise ValueError("RT source lock is not the required revision/repository")
    encoded = json.dumps(
        record["files"], sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    digest = hashlib.sha256(encoded.encode()).hexdigest()
    if digest != REQUIRED_MANIFEST or record["source_manifest_sha256"] != digest:
        raise ValueError("RT lock manifest is not the frozen S1 source manifest")
    if tree_hashes(source) != record["files"]:
        raise ValueError(
            "RT source snapshot does not match its complete frozen manifest"
        )
    return digest


def compare_headers(expected, installed):
    actual = {}
    rt_h = installed / "infini/rt.h"
    if rt_h.is_file() and not rt_h.is_symlink():
        actual["infini/rt.h"] = sha256(rt_h)
    actual.update(
        {"infini/rt/" + k: v for k, v in tree_hashes(installed / "infini/rt").items()}
    )
    if actual != expected:
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        changed = sorted(
            k for k in set(expected) & set(actual) if expected[k] != actual[k]
        )
        raise ValueError(
            f"installed RT headers differ: missing={missing}; extra={extra}; changed={changed}"
        )
    return actual


def binary_hashes(prefix):
    result = {}
    for folder in (prefix / "bin", prefix / "lib", prefix / "lib64"):
        if not folder.exists():
            continue
        for path in folder.iterdir():
            name = path.name.lower()
            if name not in (
                "libinfinirt.dll",
                "infinirt.dll",
                "libinfinirt.so",
                "libinfinirt.dylib",
            ) and not name.startswith("libinfinirt.so."):
                continue
            resolved = path.resolve()
            if prefix not in resolved.parents or not resolved.is_file():
                raise ValueError(f"RT binary resolves outside prefix: {path}")
            result[path.relative_to(prefix).as_posix()] = sha256(path)
    if not result:
        raise ValueError("no installed InfiniRT dynamic library found")
    return result


def verify_installed(args, work, run):
    source = args.rt_source.resolve()
    manifest = args.rt_source_manifest.resolve()
    prefix = args.rt_prefix.resolve()
    digest = verify_source(source, manifest)
    generated = work / "expected-rt-headers"
    run(
        [
            sys.executable,
            "-B",
            source / "scripts/generate_public_headers.py",
            "--runtime-header",
            source / "src/runtime.h",
            "--output-dir",
            generated,
            "--source-output",
            work / "expected-rt-dispatch.cc",
            "--devices",
            "cpu",
        ]
    )
    expected = tree_hashes(source / "include")
    expected.update(tree_hashes(generated))
    installed = compare_headers(expected, prefix / "include")
    verify_source(source, manifest)
    return {
        "required_rt_revision": REQUIRED_REVISION,
        "verified_source_manifest_sha256": digest,
        "source_lock_sha256": sha256(manifest),
        "verified_installed_header_sha256": installed,
        "actual_installed_binary_sha256": binary_hashes(prefix),
        "verification_level": "locked_source_and_installed_headers_match; installed_binaries_identified_only",
        "binary_source_build_verified_by_this_tool": False,
        "note": "The enclosing build report must establish the source-to-binary build chain.",
    }
