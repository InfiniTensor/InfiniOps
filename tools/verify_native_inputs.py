#!/usr/bin/env python3
"""Verify committed migration bytes against the original fixed source lock."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

REVISION = "1ca4777610d77e9063fffdb975ab35da8466104d"
PROFILE = "scripts/configs/infiniops_ops_nvidia_dense_sampling_torch_free.json"
SPECIALIZATION = re.compile(r"class\s+Operator\s*<\s*(\w+)\s*,\s*Device::Type::(kCpu|kNvidia)\s*(?:,\s*(\d+))?\s*>")


def verify_provider_inventory(native, declarations, manifest):
    if manifest.get("profile") != PROFILE:
        raise ValueError("Wrong fixed native profile")
    profile = read(safe_file(native, PROFILE))
    classes = {}
    for op in profile:
        header = safe_file(declarations, "src/base/" + op + ".h")
        names = re.findall(r"class\s+(\w+)\s*:\s*public\s+Operator\s*<", header.read_text(encoding="utf-8"))
        if len(names) != 1:
            raise ValueError("Invalid fixed public operator declaration")
        classes[names[0]] = op
    expected = []
    for header in sorted((native / "src").rglob("*.h")):
        relative = header.relative_to(native / "src").as_posix()
        if not (relative.startswith(("native/cpu/", "native/cuda/nvidia/")) or relative ==
                "linked/tvm_ffi/nvidia/ops/top_k_top_p_sampling_from_logits/flashinfer.h"):
            continue
        for cls, device, slot in SPECIALIZATION.findall(header.read_text(encoding="utf-8")):
            if cls not in classes:
                continue
            op, index = classes[cls], int(slot or 0)
            if index not in profile[op].get("implementations", []):
                continue
            expected.append({"operator": op, "cpp_name": cls,
                             "device": "cpu" if device == "kCpu" else "nvidia",
                             "slot": index, "header": relative})
    expected.sort(key=lambda p: (p["operator"], p["device"], p["slot"]))
    if manifest.get("providers") != expected:
        raise ValueError("Native provider inventory differs from the fixed profile/source")
    capabilities = [{"operator": op, "public_api_only": bool(policy.get("public_api_only")),
                     "devices": sorted({p["device"] for p in expected if p["operator"] == op})}
                    for op, policy in profile.items()]
    if manifest.get("capabilities") != capabilities:
        raise ValueError("Native capabilities differ from the fixed profile/source")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_file(root, relative):
    path = PurePosixPath(relative)
    if (not isinstance(relative, str) or path.is_absolute() or ".." in path.parts
            or "\\" in relative or ":" in relative or path.as_posix() != relative):
        raise ValueError("Invalid migration source path")
    target = root
    for part in path.parts:
        target = target / part
        if target.is_symlink():
            raise ValueError("Migration inputs must not contain symlinks")
    if not target.is_file():
        raise ValueError(f"Missing migration input: {relative}")
    return target


def verify(native, declarations, lock_path):
    fixed = read(lock_path)["projects"]["InfiniOps"]
    if fixed["revision"] != REVISION:
        raise ValueError("Wrong InfiniOps source revision")
    manifest = read(native / "source-manifest.json")
    public = read(declarations / "public-inputs.json")
    if (manifest["revision"] != REVISION or public["revision"] != REVISION
            or manifest.get("old_dispatch_imported") is not False):
        raise ValueError("Wrong migration provenance or old dispatcher retained")
    expected_native = set()
    for record in manifest["files"]:
        source, destination, digest = (record[k] for k in ("source", "destination", "sha256"))
        if destination in expected_native:
            raise ValueError("Duplicate migration destination")
        expected_native.add(destination)
        if source in {"src/operator.h", "src/tuning.h", "src/tuning.cc"}:
            raise ValueError("Old dispatcher is forbidden in the native package")
        if fixed["files"].get(source) != digest or sha(safe_file(native, destination)) != digest:
            raise ValueError(f"Native input differs from the fixed source: {destination}")
    actual_src = {p.relative_to(native).as_posix() for p in (native / "src").rglob("*") if p.is_file()}
    if actual_src != {p for p in expected_native if p.startswith("src/")}:
        raise ValueError("Unexpected or missing imported native source")
    for source, digest in public["files"].items():
        if source in {"src/operator.h", "src/config.h", "src/handle.h", "src/tuning.h"}:
            raise ValueError("Old public dispatch is forbidden")
        if fixed["files"].get(source) != digest or sha(safe_file(declarations, source)) != digest:
            raise ValueError(f"Public declaration differs from the fixed source: {source}")
    actual_public = {p.relative_to(declarations).as_posix() for p in declarations.rglob("*") if p.is_file()}
    if actual_public != set(public["files"]) | {"public-inputs.json"}:
        raise ValueError("Unexpected or missing public declaration input")
    if PROFILE not in expected_native:
        raise ValueError("Fixed profile is absent from the locked native inputs")
    verify_provider_inventory(native, declarations, manifest)
    return {"status": "VERIFIED", "revision": REVISION,
            "native_files": len(expected_native), "public_input_files": len(public["files"]),
            "sdk_qualified": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--declarations", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.native, args.declarations, args.lock)))
