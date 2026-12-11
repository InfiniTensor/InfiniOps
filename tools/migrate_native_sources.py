#!/usr/bin/env python3
"""Import the pinned LM native source closure, never the old dispatcher.

This is a development migration tool, not part of SDK configuration. The
committed result is self-contained and records every copied source byte.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
REVISION = "1ca4777610d77e9063fffdb975ab35da8466104d"
PROFILE = "scripts/configs/infiniops_ops_nvidia_dense_sampling_torch_free.json"
SPECIALIZATION = re.compile(
    r"class\s+Operator\s*<\s*(\w+)\s*,\s*Device::Type::(kCpu|kNvidia)"
    r"\s*(?:,\s*(\d+))?\s*>"
)
INCLUDES = re.compile(r'^\s*#\s*include\s*"([^"\n]+)"', re.MULTILINE)
# These names are supplied by the new compatibility SDK. Importing the old
# operator.h would retain a second complete registry/selection/cache system.
REPLACED = {"operator.h", "config.h", "handle.h"}
FORBIDDEN = {"tuning.h", "tuning.cc"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def discover(source):
    profile = read_json(source / PROFILE)
    classes = {}
    for name in profile:
        header = source / "src/base" / (name + ".h")
        text = header.read_text(encoding="utf-8")
        found = re.findall(r"class\s+(\w+)\s*:\s*public\s+Operator\s*<", text)
        if len(found) != 1:
            raise ValueError(f"Expected exactly one public operator in {header}")
        classes[found[0]] = name
    providers = []
    roots = (source / "src/native/cpu", source / "src/native/cuda/nvidia")
    for root in roots:
        for header in sorted(root.rglob("*.h")):
            for match in SPECIALIZATION.finditer(header.read_text(encoding="utf-8")):
                cls, device, slot = match.groups()
                if cls not in classes:
                    continue
                name, index = classes[cls], int(slot or 0)
                if index not in profile[name].get("implementations", []):
                    continue
                providers.append(
                    {"operator": name, "cpp_name": cls,
                     "device": "cpu" if device == "kCpu" else "nvidia",
                     "slot": index, "header": header.relative_to(source / "src").as_posix()}
                )
    # Sampling slot 16 is the fixed linked native launcher, not a Torch provider.
    sampling = "linked/tvm_ffi/nvidia/ops/top_k_top_p_sampling_from_logits/flashinfer.h"
    providers.append({"operator": "top_k_top_p_sampling_from_logits",
                      "cpp_name": classes_inv(classes, "top_k_top_p_sampling_from_logits"),
                      "device": "nvidia", "slot": 16, "header": sampling})
    providers.sort(key=lambda p: (p["operator"], p["device"], p["slot"]))
    capabilities = []
    for name, policy in profile.items():
        actual = [p for p in providers if p["operator"] == name]
        if not actual and not policy.get("public_api_only"):
            raise ValueError(f"No selected provider for required profile entry: {name}")
        capabilities.append({"operator": name, "public_api_only": bool(policy.get("public_api_only")),
                             "devices": sorted({p["device"] for p in actual})})
    return providers, capabilities


def classes_inv(classes, name):
    return next(cls for cls, op in classes.items() if op == name)


def source_closure(source, providers):
    src = (source / "src").resolve()
    pending = [src / p["header"] for p in providers]
    # The pinned Marlin preparation patch adds this include to a generated
    # third-party header, so it is absent from the unpatched C++ include graph.
    pending.append(src / "native/cuda/nvidia/ops/w4_marlin/marlin_check.h")
    files = set()
    external = set()
    while pending:
        path = pending.pop().resolve()
        if path in files:
            continue
        if src not in path.parents or path.is_symlink():
            raise ValueError(f"Source outside the pinned source tree: {path}")
        relative = path.relative_to(src).as_posix()
        if relative in REPLACED or relative.startswith("base/"):
            continue
        if relative in FORBIDDEN:
            raise ValueError(f"Old dispatch dependency must be migrated explicitly: {relative}")
        if not path.is_file():
            raise ValueError(f"Missing internal source: {relative}")
        files.add(path)
        text = path.read_text(encoding="utf-8")
        for include in INCLUDES.findall(text):
            if include in REPLACED or include.startswith("base/"):
                continue
            local, rooted = path.parent / include, src / include
            if local.is_file():
                pending.append(local)
            elif rooted.is_file():
                pending.append(rooted)
            else:
                external.add(include)
        # Non-inline launcher definitions live beside their provider/header.
        if relative.startswith(("native/", "linked/")):
            for suffix in ("*.cc", "*.cpp", "*.cu", "*.cu.in"):
                pending.extend(path.parent.glob(suffix))
    return sorted(files), sorted(external)


def declaration_closure(source, providers):
    src = source / "src"
    pending = ["dispatcher.h"] + ["base/" + name + ".h" for name in read_json(source / PROFILE)]
    native_files, _ = source_closure(source, providers)
    for path in native_files:
        pending.extend("base/" + p for p in re.findall(r'#include\s+"base/([^"\n]+)"', path.read_text(encoding="utf-8")))
    seen = set()
    while pending:
        name = pending.pop()
        if name in REPLACED:
            continue
        if name in seen:
            continue
        path = (src / name).resolve()
        if src.resolve() not in path.parents or not path.is_file() or path.is_symlink():
            raise ValueError(f"Invalid base declaration dependency: {name}")
        seen.add(name)
        text = path.read_text(encoding="utf-8")
        for dependency in INCLUDES.findall(text):
            if dependency in REPLACED:
                continue
            local, rooted = path.parent / dependency, src / dependency
            if local.is_file():
                pending.append(local.relative_to(src).as_posix())
            elif rooted.is_file():
                pending.append(dependency)
            else:
                raise ValueError(f"Unresolved public declaration dependency: {name}: {dependency}")
    return [src / name for name in sorted(seen)]


def migrate(source, destination, check=False, declarations=None):
    source, destination = source.resolve(), destination.resolve()
    sys.path.insert(0, str(ROOT / "verification"))
    from conformance.sources import check_sources

    lock = ROOT / "profiles/infini_lm/inputs/stack.lock.json"
    # Check the complete pinned stack before deriving any source. The source
    # path must be exactly the locked InfiniOps snapshot in that stack.
    if source.resolve() != (source.parent / "InfiniOps").resolve():
        raise ValueError("Expected the locked stack's InfiniOps source directory")
    result = check_sources(source.parent, lock)
    if result["status"] != "verified":
        raise ValueError("Pinned source integrity verification failed")
    providers, capabilities = discover(source)
    files, external = source_closure(source, providers)
    if declarations is not None:
        declarations = declarations.resolve()
        declaration_files = declaration_closure(source, providers)
        declaration_records = {}
        for path in declaration_files:
            relative = path.relative_to(source).as_posix()
            target = declarations / relative
            if check:
                if not target.is_file() or digest(target) != digest(path):
                    raise ValueError(f"Imported public declaration differs: {relative}")
            else:
                if target.exists() and digest(target) != digest(path):
                    raise ValueError(f"Refusing to overwrite public declaration: {target}")
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    target.write_bytes(path.read_bytes())
            declaration_records[relative] = digest(path)
        declaration_manifest = {"revision": REVISION, "repository": "InfiniTensor/InfiniOps",
                                "files": declaration_records, "hand_maintained": False}
        text = json.dumps(declaration_manifest, sort_keys=True, indent=2) + "\n"
        path = declarations / "public-inputs.json"
        if check:
            if path.read_text(encoding="utf-8") != text:
                raise ValueError("Public declaration input manifest differs")
            actual = {p.relative_to(declarations).as_posix() for p in declarations.rglob("*") if p.is_file()}
            if actual != set(declaration_records) | {"public-inputs.json"}:
                raise ValueError("Unexpected imported public declaration files")
        else:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                path.write_text(text, encoding="utf-8", newline="\n")
    expected_paths = {p.relative_to(source / "src").as_posix() for p in files}
    existing = destination / "src"
    if existing.exists():
        if existing.is_symlink():
            raise ValueError("Imported source destination must not be a symlink")
        actual_paths = set()
        for path in existing.rglob("*"):
            if path.is_symlink():
                raise ValueError("Imported source tree must not contain symlinks")
            if path.is_file():
                actual_paths.add(path.relative_to(existing).as_posix())
        unexpected = actual_paths - expected_paths
        if unexpected:
            raise ValueError(f"Unexpected imported source files: {sorted(unexpected)}")
    records = []
    for path in files:
        rel = path.relative_to(source / "src")
        target = destination / "src" / rel
        if check:
            if not target.is_file() or digest(target) != digest(path):
                raise ValueError(f"Imported source differs: {rel.as_posix()}")
        else:
            if target.exists() and digest(target) != digest(path):
                raise ValueError(f"Refusing to overwrite a modified imported file: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(path.read_bytes())
        records.append({"source": "src/" + rel.as_posix(),
                        "destination": "src/" + rel.as_posix(), "sha256": digest(path)})
    resources = [
        "scripts/prepare_flash_attention_inference.py", "scripts/prepare_marlin.py",
        "patches/flash-attention/inference.patch", "patches/marlin/w4a16.patch",
        "cmake/FlashAttentionSource.cmake", "cmake/MarlinSource.cmake",
        "THIRD_PARTY.txt",
        PROFILE,
    ]
    resources.extend(p.relative_to(source).as_posix() for p in sorted((source / "LICENSES").rglob("*")) if p.is_file())
    for relative in resources:
        path, target = source / relative, destination / relative
        if check:
            if not target.is_file() or digest(target) != digest(path):
                raise ValueError(f"Imported build resource differs: {relative}")
        else:
            if target.exists() and digest(target) != digest(path):
                raise ValueError(f"Refusing to overwrite imported build resource: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(path.read_bytes())
        records.append({"source": relative, "destination": relative, "sha256": digest(path)})
    manifest = {"format_version": 1, "repository": "InfiniTensor/InfiniOps",
                "revision": REVISION, "profile": PROFILE, "providers": providers,
                "capabilities": capabilities, "files": records,
                "external_quoted_includes": external,
                "old_dispatch_imported": False, "sdk_qualified": False}
    data = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    target = destination / "source-manifest.json"
    if check:
        if target.read_text(encoding="utf-8") != data:
            raise ValueError("Imported source manifest differs")
    else:
        destination.mkdir(parents=True, exist_ok=True)
        if not target.exists() or target.read_text(encoding="utf-8") != data:
            target.write_text(data, encoding="utf-8", newline="\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--declarations", type=Path)
    args = parser.parse_args()
    manifest = migrate(args.source, args.destination, args.check, args.declarations)
    print(json.dumps({"status": "VERIFIED" if args.check else "IMPORTED",
                      "files": len(manifest["files"]), "providers": len(manifest["providers"]),
                      "sdk_qualified": False}))
