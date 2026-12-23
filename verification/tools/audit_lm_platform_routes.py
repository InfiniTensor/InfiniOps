#!/usr/bin/env python3
"""Inventory original dispatch candidates for the fixed LM on four platform SDKs."""

import argparse
from collections import Counter, defaultdict
from contextlib import chdir
import importlib.util
import json
from pathlib import Path
import re
import sys

VERIFICATION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VERIFICATION))
from conformance.inventory import mask_cpp
from conformance.sources import read_lock, sha256_file, tree_manifest


DEVICES = {"ascend": "kAscend", "cambricon": "kCambricon", "metax": "kMetax", "hygon": "kHygon"}
OPERATOR = re.compile(
    r"\bclass\s+Operator\s*<\s*([\w:]+)\s*,\s*(?:Device\s*::\s*Type\s*::\s*)?"
    r"(\w+)\s*(?:,\s*(\d+)\s*)?>",
)
LIBRARY = re.compile(r"^library:[ \t]*([A-Za-z0-9_-]+)[ \t]*$", re.M)
TORCH_ALLOWLIST = re.compile(r"^-\s+([a-z0-9_]+)[ \t]*$", re.M)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_generator(root):
    path = root / "scripts/generate_wrappers.py"
    spec = importlib.util.spec_from_file_location("fixed_ops_generate_wrappers", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    old_path = sys.path[:]
    old_bytecode_policy = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = old_bytecode_policy
        sys.path[:] = old_path
    return module


def specializations(source, cpp_type, device, backend):
    slots = set()
    for match in OPERATOR.finditer(mask_cpp(source)):
        name, target, slot = match.groups()
        if name == cpp_type and (target == device or (backend == "torch" and target == "kDev")):
            slots.add(int(slot) if slot else 0)
    return sorted(slots)


def linked_binding(header, source, locked_files):
    descriptor = header.with_suffix(".yaml")
    match = LIBRARY.search((source / descriptor).read_text(encoding="utf-8"))
    if not match or descriptor.as_posix() not in locked_files:
        raise ValueError(f"Missing frozen linked descriptor for {header}")
    library = descriptor.parents[2] / (match[1] + ".yaml")
    if library.as_posix() not in locked_files:
        raise ValueError(f"Missing library record for {descriptor}")
    return {"binding": descriptor.as_posix(), "library_manifest": library.as_posix(),
            "transport": header.parts[2]}


def decode_route(path, source, cpp_type, device, locked_files):
    path = Path(path)
    key = path.as_posix()
    if key not in locked_files:
        raise ValueError(f"Selection is outside the frozen source: {path}")
    if path.parts[:2] == ("src", "linked"):
        backend = "linked"
    elif path.parts[:2] == ("src", "torch"):
        backend = "torch"
    elif path.parts[:2] == ("src", "native"):
        backend = "native"
    else:
        raise ValueError(f"Unclassified fixed implementation header: {path}")
    slots = specializations((source / path).read_text(encoding="utf-8"), cpp_type, device, backend)
    if not slots:
        return None
    result = {"kind": backend, "header": key, "header_sha256": locked_files[key], "slots": slots}
    if backend == "linked":
        result.update(linked_binding(path, source, locked_files))
    return result


def audit(source, source_lock, inventory_path, manifest_path):
    source = source.resolve()
    if source.name != "InfiniOps":
        raise ValueError("The fixed source directory must be named InfiniOps")
    project = read_lock(source_lock)["projects"]["InfiniOps"]
    if tree_manifest(source) != project["files"]:
        raise ValueError(f"Fixed InfiniOps source differs: {source}")
    catalog = load(inventory_path)
    manifest = load(manifest_path)
    classes = {item["operator"]: item["class_name"] for item in catalog["profile"]["entries"]}
    candidate_classes = {item["operator"] for item in manifest["capabilities"]}
    if classes.keys() != candidate_classes:
        raise ValueError("LM operator names and canonical build recipe differ")
    referenced = Counter(catalog["lm_class_references"]) if catalog.get("kind") == "legacy-abi-projection" else Counter(
        (entry["template_argument"] or entry["target"]).removeprefix("infini::ops::")
        for entry in catalog["call_forms"]
        if entry["project"] == "InfiniLM"
    )
    allowlist = set(TORCH_ALLOWLIST.findall((source / "scripts/torch_ops.yaml").read_text(encoding="utf-8")))
    # The original scanner selects headers without calling CMake, touching its
    # generated directory, finding dependencies, or opening a device.
    original = load_generator(source)
    audit_rows = defaultdict(dict)
    candidate_slots = defaultdict(set)
    for route in manifest["providers"]:
        candidate_slots[route["device"], route["operator"]].add(route["slot"])
    for platform, device in DEVICES.items():
        with chdir(source):
            try:
                selected = original._get_all_ops([platform], with_torch=True, with_linked=True)
            except UnicodeDecodeError as error:
                raise ValueError("Run Python in UTF-8 mode (-X utf8) for the fixed generator") from error
        for op, declared_type in sorted(classes.items()):
            cpp_type = original._op_relative_type(op)
            if declared_type != cpp_type:
                raise ValueError(f"Fixed generator class differs for {op}: {cpp_type}")
            row = {"cpp_class": cpp_type, "fixed_lm_lexical_call_forms": referenced[cpp_type],
                   "aten_allowlist_name": op in allowlist,
                   "candidate_lm_native_package_slots": sorted(candidate_slots[platform, op]),
                   "headers": []}
            paths = {item.path for item in selected.get(op, [])}
            for path in sorted(paths):
                info = decode_route(path, source, cpp_type, device, project["files"])
                if info is not None:
                    row["headers"].append(info)
            audit_rows[platform][op] = row

    summary = {}
    for platform, rows in audit_rows.items():
        counts = Counter()
        for row in rows.values():
            kinds = {route["kind"] for route in row["headers"]}
            counts.update(kinds)
            if not kinds:
                counts["no_shipped_specialization_detected"] += 1
            elif "native" not in kinds:
                counts["only_optional_shipped_routes"] += 1
        summary[platform] = {name: counts[name] for name in (
            "native", "torch", "linked", "only_optional_shipped_routes", "no_shipped_specialization_detected",
        )}
    return {
        "fixed_infiniops_revision": project["revision"],
        "source_lock_sha256": sha256_file(source_lock),
        "lm_inventory_sha256": sha256_file(inventory_path),
        "candidate_native_manifest_sha256": sha256_file(manifest_path),
        "family_count": len(classes),
        "scope": ("Original generator header candidates and explicitly written slots from frozen source. "
                  "Slot, compile guards, ATen code generation, loaded vendor DSOs, default route, "
                  "runtime support and performance require separate platform baseline evidence."),
        "platforms": {name: {"counts": summary[name], "operators": dict(audit_rows[name])} for name in DEVICES},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    inputs = VERIFICATION.parent / "profiles/infini_lm/inputs"
    report = audit(args.source, inputs / "stack.lock.json", inputs / "lm-inventory.json",
                   VERIFICATION.parent / "providers/lm_native/source-manifest.json")
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
