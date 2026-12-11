#!/usr/bin/env python3
"""Bind a restored LM runtime to the original payload without copying its file list."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conformance.sources import manifest_digest, sha256_file, tree_manifest, write_json_new


_INSTALL_METADATA = frozenset({"RECORD", "INSTALLER", "REQUESTED", "direct_url.json"})


def payload(files):
    """Include every file apart from pip-generated installation records and entry scripts."""
    return {
        name: digest
        for name, digest in files.items()
        if not name.startswith("bin/")
        and not (".dist-info/" in name and Path(name).name in _INSTALL_METADATA)
    }


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def freeze(reference, reference_sha256):
    if sha256_file(reference) != reference_sha256:
        raise ValueError("Original runtime lock hash differs")
    lock = read(reference)
    if manifest_digest(lock["files"]) != lock["manifest_sha256"]:
        raise ValueError("Original runtime manifest hash differs")
    files = payload(lock["files"])
    if not files:
        raise ValueError("Original runtime payload is empty")
    return {
        "format_version": 1,
        "original_lock_sha256": reference_sha256,
        "payload_manifest_sha256": manifest_digest(files),
        "payload_files": len(files),
        "packages_sha256": manifest_digest(lock["packages"]),
        "python_sha256": lock["python_sha256"],
    }


def verify(reference_summary, restored_lock):
    expected = read(reference_summary)
    restored = read(restored_lock)
    if expected["format_version"] != 1:
        raise ValueError("Unknown runtime reference summary format")
    actual = tree_manifest(Path(restored["site"]))
    if actual != restored["files"] or manifest_digest(actual) != restored["manifest_sha256"]:
        raise ValueError("Restored runtime directory differs from its lock")
    if sha256_file(Path(restored["python"])) != restored["python_sha256"]:
        raise ValueError("Restored Python executable differs from its lock")
    files = payload(actual)
    actual_digest = manifest_digest(files)
    matches = (len(files) == expected["payload_files"]
               and actual_digest == expected["payload_manifest_sha256"]
               and manifest_digest(restored["packages"]) == expected["packages_sha256"]
               and restored["python_sha256"] == expected["python_sha256"])
    return {
        "status": "RUNTIME_PAYLOAD_MATCHES" if matches else "RUNTIME_PAYLOAD_DIFFERS",
        "payload_matches": matches,
        "original_lock_sha256": expected["original_lock_sha256"],
        "restored_lock_sha256": sha256_file(restored_lock),
        "original_summary_sha256": sha256_file(reference_summary),
        "payload_manifest_sha256": actual_digest,
        "payload_files": len(files),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    reference = commands.add_parser("freeze")
    reference.add_argument("--lock", type=Path, required=True)
    reference.add_argument("--lock-sha256", required=True)
    reference.add_argument("--output", type=Path, required=True)
    restore = commands.add_parser("verify")
    restore.add_argument("--reference-summary", type=Path, required=True)
    restore.add_argument("--restored-lock", type=Path, required=True)
    restore.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        write_json_new(args.output, freeze(args.lock, args.lock_sha256))
        return 0
    report = verify(args.reference_summary, args.restored_lock)
    write_json_new(args.output, report)
    return 0 if report["payload_matches"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
