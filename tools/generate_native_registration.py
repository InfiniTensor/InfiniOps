#!/usr/bin/env python3
"""Generate direct-constructor adapters for the pinned native source package."""

import argparse
import hashlib
import json
from pathlib import Path
import re

DEVICES = {"cpu": "kCpu", "nvidia": "kNvidia"}


def write_changed(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8", newline="\n")


def add_adapter_enabled(audit_path, devices):
    if audit_path is None:
        return False
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if (
        audit.get("version") != 1
        or audit.get("transformation_version") != 1
        or audit.get("revision") != "1ca4777610d77e9063fffdb975ab35da8466104d"
        or audit.get("operator") != "Add"
        or type(audit.get("enabled")) is not bool
        or audit.get("devices") != sorted(devices)
        or audit.get("qualified_full_overload_hash")
        != "9f832035dced3f7c43c8b0ea76baec3e39c1a337a3364d39444eeb18931b37bf"
    ):
        raise ValueError("Invalid private Add execution audit")
    expected = set()
    if audit["enabled"]:
        if "cpu" in devices:
            expected.add("lm_add_cpu.h")
        if "nvidia" in devices:
            expected.update(("lm_add_cuda.h", "lm_add_nvidia.h"))
    if set(audit.get("generated", {})) != expected:
        raise ValueError("Missing/stale private Add execution output")
    for name in expected:
        path = audit_path.parent / name
        if (
            path.is_symlink()
            or hashlib.sha256(path.read_bytes()).hexdigest()
            != audit["generated"][name]["generated_sha256"]
        ):
            raise ValueError("Private Add execution output differs from its audit")
    return audit["enabled"]


def generate(manifest_path, output, devices, adapter_audit=None):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("old_dispatch_imported") is not False:
        raise ValueError("Native migration must exclude the old dispatcher")
    chosen = [p for p in manifest["providers"] if p["device"] in devices]
    if not chosen:
        raise ValueError("No native providers selected")
    borrowed_add = add_adapter_enabled(adapter_audit, devices)
    if borrowed_add:
        # An alternative concrete type occupies the same sole original route;
        # it is never an additional provider or runtime selection preference.
        for device in devices:
            adds = [
                p for p in chosen if p["operator"] == "add" and p["device"] == device
            ]
            expected_header = (
                "native/cpu/ops/add/add.h"
                if device == "cpu"
                else "native/cuda/nvidia/ops/add/kernel.h"
            )
            if adds != [
                {
                    "operator": "add",
                    "cpp_name": "Add",
                    "device": device,
                    "slot": 0,
                    "header": expected_header,
                }
            ]:
                raise ValueError(
                    "Private Add adaptation requires the unchanged single original slot"
                )
    sources, symbols, seen = [], [], set()
    output.mkdir(parents=True, exist_ok=True)
    for provider in chosen:
        op, cls, device, slot, header = (
            provider[k] for k in ("operator", "cpp_name", "device", "slot", "header")
        )
        if (
            not re.fullmatch(r"[a-z][a-z0-9_]*", op)
            or not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", cls)
            or type(slot) is not int
            or not 0 <= slot < 32
            or device not in DEVICES
            or not re.fullmatch(r"(?:[a-z0-9_]+/)+[a-z0-9_]+\.h", header)
        ):
            raise ValueError("Invalid native provider manifest entry")
        symbol = f"register_lm_native_{device}_{op}_{slot}"
        if symbol in seen:
            raise ValueError("Duplicate native registration")
        seen.add(symbol)
        # The fixed NVIDIA recipe instantiated CPU kernels in CUDA dispatch
        # units too. Keep its host frontend; CPU-only builds remain plain C++.
        suffix = ".cu" if "nvidia" in devices else ".cc"
        filename = symbol + suffix
        concrete = f"Operator<{cls}, Device::Type::{DEVICES[device]}, {slot}>"
        if borrowed_add and op == "add":
            header = f"adapters/add/{device}_provider.h"
            concrete = "lm_add::Cpu" if device == "cpu" else "lm_add::Nvidia"
        platform_prelude = (
            '#include "native/cuda/nvidia/data_type_.h"\n' if device == "nvidia" else ""
        )
        text = f'''// Generated from the pinned native source manifest; do not edit.
#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>
{platform_prelude}#include "{header}"
namespace infini::ops::sdk {{
INFINIOPS_INTERNAL void {symbol}(Registry& registry) {{
  compat::Binding<{cls}>::template add<{concrete}>(
      registry, "lm.native.{device}.{op}.{slot}", Device::Type::{DEVICES[device]}, {slot},
      compat::legacy_interface_only);
}}
}}
'''
        write_changed(output / filename, text)
        sources.append(filename)
        symbols.append(symbol)
    aggregate = "lm_native_registry.cc"
    declarations = "\n".join(
        f"INFINIOPS_INTERNAL void {s}(Registry&);" for s in symbols
    )
    calls = "\n".join(f"  {s}(registry);" for s in symbols)
    write_changed(
        output / aggregate,
        "#include <infini/ops/provider_sdk.h>\nnamespace infini::ops::sdk {\n"
        + declarations
        + "\nINFINIOPS_INTERNAL void register_lm_native_providers(Registry& registry) {\n"
        + calls
        + "\n}\n}\n",
    )
    sources.append(aggregate)
    # CMake reads a file rather than expanding hundreds of command-line args.
    write_changed(
        output / "sources.cmake",
        "set(INFINIOPS_LM_REGISTRATION_SOURCES\n"
        + "".join(f'  "${{CMAKE_CURRENT_LIST_DIR}}/{s}"\n' for s in sources)
        + ")\n",
    )
    expected = set(sources) | {"sources.cmake", ".generated-files.json"}
    owned = output / ".generated-files.json"
    if owned.exists():
        for name in json.loads(owned.read_text(encoding="utf-8")):
            if Path(name).name != name:
                raise ValueError("Invalid native generation manifest")
            if name not in expected:
                (output / name).unlink(missing_ok=True)
    write_changed(owned, json.dumps(sorted(expected)) + "\n")
    return len(chosen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--devices", choices=tuple(DEVICES), nargs="+", required=True)
    parser.add_argument("--add-adapter-audit", type=Path)
    args = parser.parse_args()
    print(generate(args.manifest, args.output, args.devices, args.add_adapter_audit))
