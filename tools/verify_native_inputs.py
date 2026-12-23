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


def provider_inventory(native, declarations, manifest):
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
    capabilities = [{"operator": op, "public_api_only": bool(policy.get("public_api_only")),
                     "devices": sorted({p["device"] for p in expected if p["operator"] == op})}
                    for op, policy in profile.items()]
    return expected, capabilities


def verify_provider_inventory(native, declarations, manifest):
    expected, capabilities = provider_inventory(native, declarations, manifest)
    if manifest.get("providers") != expected:
        raise ValueError("Native provider inventory differs from the fixed profile/source")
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


def write_input(path, data):
    """Only update a private build input when its content changes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f"Symlink in generated input: {path}")
    if not path.exists() or path.read_bytes() != data:
        path.write_bytes(data)


def stage(root, native, declarations, lock_path):
    """Project immutable package inputs into the donor's private include namespace."""
    fixed = read(lock_path)["projects"]["InfiniOps"]
    if fixed["revision"] != REVISION:
        raise ValueError("Wrong InfiniOps source revision")
    inputs = {}
    dependencies = [root / "providers/common/pinned/1ca4777.inputs",
                    root / "profiles/infini_lm/inputs/compatibility.inputs"]
    for index in tuple(dependencies):
        for line in index.read_text(encoding="utf-8").splitlines():
            logical, owner = line.split()
            if logical in inputs or logical not in fixed["files"]:
                raise ValueError(f"Duplicate or unknown frozen input: {logical}")
            source = safe_file(root, owner)
            digest = fixed["files"][logical]
            if sha(source) != digest:
                raise ValueError(f"Native input differs from the fixed source: {logical}")
            inputs[logical] = source
            dependencies.append(source)
    # Source order and serialized bytes are part of the existing Graph audit.
    names = sorted(k for k in inputs if k.startswith("src/"))
    names.extend(k for k in inputs if not k.startswith("src/"))
    manifest = dict(format_version=1, repository="InfiniTensor/InfiniOps",
                    revision=REVISION, profile=PROFILE, sdk_qualified=False,
                    old_dispatch_imported=False, files=[], external_quoted_includes=[
                        "awq_marlin_repack.cu", "core/scalar_type.hpp", "cublas_v2.h", "flash.h",
                        "flash_fwd_launch_template.h", "gptq_marlin_repack.cu", "marlin.cuh", "num_splits.h"])
    for name in names:
        path = PurePosixPath(name)
        if (not name or path.is_absolute() or ".." in path.parts or "\\" in name
                or ":" in name or path.as_posix() != name):
            raise ValueError(f"Invalid frozen input: {name}")
        if any((native / p).is_symlink() for p in path.parents):
            raise ValueError(f"Symlink in generated input: {name}")
        write_input(native / name, inputs[name].read_bytes())
        dependencies.append(native / name)
        manifest["files"].append(dict(source=name, destination=name, sha256=fixed["files"][name]))
    manifest["providers"], manifest["capabilities"] = provider_inventory(native, declarations, manifest)
    data = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    if hashlib.sha256(data).hexdigest() != "859fec7b6c6503d71bf1e8f262dce01a47872caef5b777e0e4196ee72ce14c75":
        raise ValueError("Derived native inventory differs from the audited release")
    write_input(native / "source-manifest.json", data)
    write_input(native / "dependencies.txt", "".join(p.as_posix() + "\n" for p in dependencies).encode())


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
    parser.add_argument("--stage-from", type=Path)
    args = parser.parse_args()
    if args.stage_from:
        stage(args.stage_from.resolve(), args.native, args.declarations, args.lock)
    print(json.dumps(verify(args.native, args.declarations, args.lock)))
