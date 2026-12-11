#!/usr/bin/env python3
"""Check a selected ELF against both frozen linked FlashAttention exports."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys

VERIFICATION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VERIFICATION))
from conformance.sources import read_lock, sha256_file


OPS = ("flash_attn_varlen_func", "flash_attn_with_kvcache")
DEVICES = ("cambricon", "metax", "hygon")


def load_resolver(source):
    path = source / "scripts/resolve_linked_ops.py"
    spec = importlib.util.spec_from_file_location("pinned_flash_linked_resolver", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    previous_path = sys.path[:]
    previous_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = previous_path
        sys.dont_write_bytecode = previous_bytecode
    return module


def audit(source, lock, library, expected_sha, device):
    if device not in DEVICES:
        raise ValueError(f"Unsupported linked FlashAttention platform {device}")
    project = read_lock(lock)["projects"]["InfiniOps"]
    relative_root = f"src/linked/torch/{device}"
    required_files = ["scripts/resolve_linked_ops.py", "scripts/ops_config.py",
                      f"{relative_root}/flash_attn.yaml"]
    required_files.extend(f"{relative_root}/ops/{name}/flash_attn.yaml" for name in OPS)
    wrappers = {
        name: [f"{relative_root}/ops/{name}/flash_attn.{suffix}" for suffix in ("h", "cc")]
        for name in OPS
    }
    required_files.extend(path for sources in wrappers.values() for path in sources)
    for name in required_files:
        if sha256_file(source / name) != project["files"].get(name):
            raise ValueError(f"Frozen resolver, binding or consumer source differs: {name}")

    digest = sha256_file(library)
    if digest != expected_sha:
        raise ValueError("Selected FlashAttention ELF differs from its expected SHA-256")
    resolver = load_resolver(source)
    bindings = resolver._load_bindings(source / relative_root, device, "torch", set(OPS), None)
    if len(bindings) != len(OPS) or {binding.name for binding in bindings} != set(OPS):
        raise ValueError("Frozen linked resolver did not return exactly both attention routes")
    nm, readelf = resolver._inspect_dynamic_symbols(library, "nm", "readelf", "c++filt")
    rows = []
    for binding in bindings:
        if binding.library != "flash_attn" or not binding.required_symbols:
            raise ValueError(f"Unexpected frozen linked binding for {binding.name}")
        matching = {}
        match_scope = {}
        observed = {}
        for required in binding.required_symbols:
            symbol, delimiter, _ = required.partition("(")
            match_scope[required] = "demangled_export" if delimiter else "export_name_only"
            matching[required] = all(any(resolver._matches_required_symbol(value, required)
                                         for value in table) for table in (nm, readelf))
            observed[required] = sorted(value for value in nm | readelf
                                        if value == symbol or value.startswith(symbol + "("))
        rows.append({"operator": binding.name, "matched": all(matching.values()),
                     "required_symbol_matches": matching, "symbol_match_scope": match_scope,
                     "named_exports": observed,
                     "frozen_consumer_sources": {
                         path: project["files"][path] for path in wrappers[binding.name]
                     }})
    if sha256_file(library) != digest:
        raise ValueError("Selected FlashAttention ELF changed during inspection")
    complete = all(row["matched"] for row in rows)
    return {
        "status": "FROZEN_LINKED_SYMBOLS_MATCH" if complete else "FROZEN_LINKED_SYMBOLS_DIFFER",
        "scope": ("Static ELF export check using the frozen resolver. Bare C exports do not encode a "
                  "parameter or return ABI. Dynamic loading and vendor execution remain separate."),
        "abi_qualified": False,
        "platform": device,
        "fixed_infiniops_revision": project["revision"],
        "library_name": library.name,
        "library_sha256": digest,
        "library_bytes": library.stat().st_size,
        "routes": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--lock", type=Path, default=VERIFICATION.parent / "profiles/infini_lm/inputs/stack.lock.json")
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--device", choices=DEVICES, required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.source.resolve(), args.lock, args.library.resolve(), args.sha256, args.device)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    return 0 if result["status"] == "FROZEN_LINKED_SYMBOLS_MATCH" else 1


if __name__ == "__main__":
    raise SystemExit(main())
