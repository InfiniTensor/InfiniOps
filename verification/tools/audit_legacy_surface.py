#!/usr/bin/env python3
"""Inventory source candidates from the pinned InfiniOps lock."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import re


ROOT = Path(__file__).resolve().parents[2]
PUBLIC_CLASS = re.compile(r"\bclass\s+(\w+)\s*:\s*public\s+Operator\s*<\s*\1\b")
SPECIALIZATION = re.compile(r"\bclass\s+Operator\s*<\s*(\w+)\s*,\s*[^,>]+")
ATEN_NAME = re.compile(r"^-\s+([a-z0-9_]+)[ \t]*$", re.M)
SOURCE_EXTENSIONS = {".h", ".cuh", ".cu", ".cc", ".cpp"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit(source, lock, migration):
    native = defaultdict(set)
    public = {}
    linked = []
    aten = []
    for name, digest in lock["files"].items():
        path = PurePosixPath(name)
        is_public = name.startswith("src/base/") and path.suffix == ".h"
        is_native = name.startswith("src/native/") and "/ops/" in name and path.suffix in SOURCE_EXTENSIONS
        is_linked = name.startswith("src/linked/") and path.suffix == ".yaml"
        if not (is_public or is_native or is_linked or name == "scripts/torch_ops.yaml"):
            continue
        contents = (source / name).read_bytes()
        if hashlib.sha256(contents).hexdigest() != digest:
            raise ValueError(f"legacy source differs from the lock: {name}")
        text = contents.decode("utf-8")
        if is_public:
            found = PUBLIC_CLASS.search(text)
            if found:
                public[path.stem] = found[1]
        if is_native:
            prefix, relative = name.split("/ops/", 1)
            platform = PurePosixPath(prefix).name
            if platform != "cuda" and SPECIALIZATION.search(text):
                native[platform].add(relative.split("/")[0])
        if is_linked:
            linked.append(name)
        if name == "scripts/torch_ops.yaml":
            aten = sorted(set(ATEN_NAME.findall(text)))

    profile = {row["operator"] for row in migration["capabilities"]}
    provider_counts = defaultdict(int)
    for provider in migration["providers"]:
        provider_counts[provider["device"]] += 1
    return {
        "legacy_revision": lock["revision"],
        "scope": "Locked source inventory. Native entries are directory names, not qualified runtime providers. ATen allowlist names are not built overloads.",
        "base_declarations": dict(sorted(public.items())),
        "base_declarations_outside_profile": sorted(set(public) - profile),
        "profile": sorted(profile),
        "profile_public_only": sorted(
            row["operator"] for row in migration["capabilities"] if row["public_api_only"]
        ),
        "profile_provider_records_by_device": dict(sorted(provider_counts.items())),
        "native_specialization_directories_by_platform": {
            platform: sorted(ops) for platform, ops in sorted(native.items())
        },
        "aten_allowlist_base_names": aten,
        "linked_yaml_descriptors": sorted(linked),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    stack = load(ROOT / "profiles/infini_lm/inputs/stack.lock.json")
    manifest = load(ROOT / "providers/lm_native/source-manifest.json")
    result = audit(args.source, stack["projects"]["InfiniOps"], manifest)
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
