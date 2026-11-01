#!/usr/bin/env python3
"""Assemble a fresh candidate Ops installation with byte-identical RT/CCL.

Never overlays a legacy SDK. Runtime files are admitted only by their component
install manifests and a previously recorded complete legacy SDK digest table.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys

VERIFICATION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VERIFICATION))
from conformance.baseline_build import _run  # noqa: E402
from conformance.sources import (  # noqa: E402
    _no_symlink,
    sha256_file,
    tree_manifest,
    manifest_digest,
    write_json_new,
)


def component_relative(component, entry, legacy_prefix):
    source = _no_symlink(entry)
    try:
        relative = source.relative_to(_no_symlink(legacy_prefix)).as_posix()
    except ValueError as error:
        raise ValueError(
            "Component install manifest escaped the legacy prefix"
        ) from error
    if component == "InfiniRT":
        allowed = relative in {
            "lib/libinfinirt.so",
            "include/infini/rt.h",
        } or relative.startswith(("include/infini/rt/", "lib/cmake/InfiniRT/"))
    elif component == "InfiniCCL":
        allowed = relative in {
            "lib/libinfiniccl.so",
            "bin/icclrun",
        } or relative.startswith(
            ("include/infiniccl/", "lib/infiniccl/", "lib/cmake/InfiniCCL/")
        )
    else:
        allowed = False
    if not allowed:
        raise ValueError("Non-component file in runtime manifest: " + relative)
    return relative


def audit_needed(text):
    needed = re.findall(r"\(NEEDED\).*?\[([^]]+)\]", text)
    if not needed or any("/" in name or "infiniops" in name.lower() for name in needed):
        raise ValueError(
            "Candidate Ops has absolute/self/old-Ops dependency or no dynamic dependency evidence"
        )
    paths = re.findall(r"\((?:RPATH|RUNPATH)\).*?\[([^]]*)\]", text)
    if any(part.startswith("/") for value in paths for part in value.split(":")):
        raise ValueError("Installed candidate Ops retains absolute search paths")
    return needed


def assembly_destinations(build, legacy, output, prefix=None):
    """Resolve fresh output locations before touching any installation tree."""
    build, legacy, output = (
        _no_symlink(path).resolve() for path in (build, legacy, output)
    )
    prefix = _no_symlink(
        prefix if prefix is not None else build.parent / "sdk"
    ).resolve()

    def overlaps(left, right):
        return left == right or left in right.parents or right in left.parents

    if overlaps(prefix, output) or any(
        overlaps(destination, protected)
        for destination in (prefix, output)
        for protected in (build, legacy)
    ):
        raise ValueError(
            "Candidate prefix/evidence must not overlap each other or the legacy/build trees"
        )
    if prefix.exists() or output.exists():
        raise ValueError("Candidate SDK and assembly evidence must be new paths")
    return build, legacy, prefix, output


def assemble(build, legacy, legacy_lock, cmake, output, prefix=None):
    build, legacy, prefix, output = assembly_destinations(build, legacy, output, prefix)
    locked = json.loads(Path(legacy_lock).read_text())
    if (
        tree_manifest(legacy) != locked["files"]
        or manifest_digest(locked["files"]) != locked["manifest_sha256"]
    ):
        raise ValueError("Legacy SDK no longer matches its recorded recovery manifest")
    output.mkdir(parents=True)
    report = {
        "format_version": 1,
        "status": "FAILED",
        "sdk_qualified": False,
        "scope": "Fresh candidate Ops + exact manifest RT/CCL + fixed external NCCL; no legacy Ops overlay",
        "candidate_prefix": str(prefix),
        "legacy_prefix": str(legacy),
        "files": {},
        "commands": [],
        "errors": [],
    }
    try:
        result = _run(
            [str(cmake), "--install", str(build), "--prefix", str(prefix)],
            cwd=build,
            env=dict(os.environ),
            log_path=output / "install.log",
            timeout=600,
        )
        report["commands"].append(result)
        if result["returncode"] != 0:
            raise ValueError("Candidate Ops installation failed")
        installed = tree_manifest(prefix)
        ops_manifest = build / "install_manifest.txt"
        declared = {
            Path(line).relative_to(prefix).as_posix()
            for line in ops_manifest.read_text().splitlines()
        }
        if declared != set(installed):
            raise ValueError(
                "Fresh candidate install differs from its own install manifest"
            )
        report["candidate_install_manifest_sha256"] = sha256_file(ops_manifest)
        report["files"] = {
            name: {"source_component": "candidate_Ops_install", "sha256": digest}
            for name, digest in installed.items()
        }
        for component in ("InfiniRT", "InfiniCCL"):
            manifest = legacy.parent / "build" / component / "install_manifest.txt"
            entries = manifest.read_text().splitlines()
            if not entries or len(entries) != len(set(entries)):
                raise ValueError("Empty/duplicate runtime install manifest")
            for entry in entries:
                relative = component_relative(component, entry, legacy)
                source, destination = legacy / relative, prefix / relative
                digest = sha256_file(source)
                if digest != locked["files"].get(relative):
                    raise ValueError("Runtime file differs from recorded legacy SDK")
                if destination.exists():
                    raise ValueError(
                        "Candidate Ops/runtime manifest collision: " + relative
                    )
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
                if sha256_file(destination) != digest:
                    raise ValueError("Runtime copy checksum mismatch")
                report["files"][relative] = {
                    "source_component": component,
                    "source": str(source),
                    "install_manifest": str(manifest),
                    "install_manifest_sha256": sha256_file(manifest),
                    "sha256": digest,
                }
        for name in ("libnccl.so", "libnccl.so.2"):
            relative = "lib/" + name
            source, destination = legacy / relative, prefix / relative
            digest = sha256_file(source)
            if digest != locked["files"].get(relative) or destination.exists():
                raise ValueError("Fixed external NCCL hash/collision mismatch")
            shutil.copy2(source, destination)
            report["files"][relative] = {
                "source_component": "fixed_external_NCCL",
                "source": str(source),
                "sha256": digest,
            }
        for name in ("sampling.so", "libtvm_ffi.so"):
            relative = "lib/" + name
            if installed.get(relative) != locked["files"].get(relative):
                raise ValueError(
                    "Candidate installed sampling/TVM is missing or differs from fixed legacy binary"
                )
        result = _run(
            ["/usr/bin/readelf", "-d", str(prefix / "lib/libinfiniops.so")],
            cwd=output,
            env=dict(os.environ),
            log_path=output / "ops-readelf.log",
            timeout=60,
        )
        report["commands"].append(result)
        if result["returncode"] != 0:
            raise ValueError("Candidate ELF inspection failed")
        report["needed"] = audit_needed((output / "ops-readelf.log").read_text())
        actual = tree_manifest(prefix)
        if actual != {name: item["sha256"] for name, item in report["files"].items()}:
            raise ValueError("Candidate SDK contains untracked or changed files")
        if tree_manifest(legacy) != locked["files"]:
            raise ValueError("Legacy SDK changed during assembly")
        if actual["lib/libinfiniops.so"] == locked["files"]["lib/libinfiniops.so"]:
            raise ValueError("Candidate Ops unexpectedly equals legacy Ops")
        report.update(
            status="ASSEMBLED_AND_AUDITED",
            manifest_sha256=manifest_digest(actual),
            legacy_manifest_sha256=locked["manifest_sha256"],
            tool_sha256=sha256_file(Path(__file__).resolve()),
        )
    except Exception as error:
        report["errors"].append(str(error))
    write_json_new(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("build", "legacy", "legacy-lock", "cmake", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument(
        "--prefix",
        type=Path,
        help="Fresh candidate SDK destination; defaults to BUILD/../sdk",
    )
    args = parser.parse_args()
    report = assemble(
        args.build, args.legacy, args.legacy_lock, args.cmake, args.output, args.prefix
    )
    print(json.dumps({"status": report["status"], "errors": report["errors"]}))
    return 0 if report["status"] == "ASSEMBLED_AND_AUDITED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
