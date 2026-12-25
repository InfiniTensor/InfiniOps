#!/usr/bin/env python3
"""Generate direct-constructor adapters for the pinned native source package."""

import argparse
import hashlib
import json
from pathlib import Path
import re

DEVICES = {"cpu": "kCpu", "nvidia": "kNvidia"}
FUSED_GRAPH_MANIFEST_SHA256 = (
    "859fec7b6c6503d71bf1e8f262dce01a47872caef5b777e0e4196ee72ce14c75"
)
# A private, fixed-import storage optimization. New providers and other devices
# cannot acquire it by matching an operator name or registration order.
FUSED_GRAPH_ROUTES = frozenset(
    ("nvidia", name, 0)
    for name in (
        "copy",
        "embedding",
        "flash_attn_with_kvcache",
        "fused_add_rms_norm",
        "gemm",
        "reshape_and_cache_flash",
        "rotary_embedding",
        "silu_and_mul",
    )
)


def write_changed(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_bytes(text.encode("utf-8"))


def _adapter_enabled(audit_path, devices, operator, stem, full_hash, protocol=1):
    if audit_path is None:
        return False
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if (
        audit.get("version") != protocol
        or audit.get("transformation_version") != protocol
        or audit.get("revision") != "1ca4777610d77e9063fffdb975ab35da8466104d"
        or audit.get("operator") != operator
        or type(audit.get("enabled")) is not bool
        or audit.get("devices") != sorted(devices)
        or audit.get("qualified_full_overload_hash") != full_hash
    ):
        raise ValueError(f"Invalid private {operator} execution audit")
    if protocol == 2:
        if (
            type(audit.get("prepared_metadata_requested")) is not bool
            or type(audit.get("prepared_metadata_enabled")) is not bool
            or audit["prepared_metadata_enabled"]
            != (audit["enabled"] and audit["prepared_metadata_requested"])
            or audit.get("preparation_base_sha256")
            != "bdd7d18c2c3c62d02fe2682ac3ec3ad568e99ff7cd81d299801cd6825920aa21"
            or audit.get("qualified_short_overload_hash")
            != "450478145c9c0e907f5e257ce04767318e8e92786865ba30c36d1b72c5021f2d"
        ):
            raise ValueError("Invalid private RMS preparation audit")
    expected = set()
    if audit["enabled"]:
        if "cpu" in devices:
            expected.add(f"{stem}_cpu.h")
        if "nvidia" in devices:
            expected.update((f"{stem}_cuda.h", f"{stem}_nvidia.h"))
        if protocol == 2 and audit["prepared_metadata_enabled"]:
            expected.add("lm_rms_prepared_metadata.h")
    if set(audit.get("generated", {})) != expected:
        raise ValueError(f"Missing/stale private {operator} execution output")
    for name in expected:
        path = audit_path.parent / name
        if (
            path.is_symlink()
            or hashlib.sha256(path.read_bytes()).hexdigest()
            != audit["generated"][name]["generated_sha256"]
        ):
            raise ValueError(
                f"Private {operator} execution output differs from its audit"
            )
    return audit["enabled"]


def add_adapter_enabled(audit_path, devices):
    return _adapter_enabled(
        audit_path,
        devices,
        "Add",
        "lm_add",
        "9f832035dced3f7c43c8b0ea76baec3e39c1a337a3364d39444eeb18931b37bf",
    )


def rms_adapter_enabled(audit_path, devices):
    return _adapter_enabled(
        audit_path,
        devices,
        "RmsNorm",
        "lm_rms",
        "514d0712d8a0ba3e38eb11e2e80d8046f715616b7e0fee0bdd0a3897945d5c36",
        protocol=2,
    )

def provider_overrides(manifest_path, manifest, compatibility_root=None):
    """Explicit private source replacements retain the frozen physical routes."""
    root = manifest_path.parent.resolve()
    adapter_root = (root if compatibility_root is None else compatibility_root.resolve()) / "adapters"
    if compatibility_root is not None and not adapter_root.is_dir():
        raise ValueError(f"Missing private adapter directory: {adapter_root}")
    routes = {(p["operator"], p["device"], p["slot"]): p for p in manifest["providers"]}
    result = {}
    for path in sorted(adapter_root.glob("**/provider.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(data, dict) or set(data) != {"version", "overrides"} or
            type(data["version"]) is not int or data["version"] != 1 or not isinstance(data["overrides"], list)):
            raise ValueError("invalid private provider override package")
        for item in data["overrides"]:
            if (not isinstance(item, dict) or set(item) != {
                "operator", "device", "slot", "pinned_header_sha256", "header", "concrete"
            } or type(item["slot"]) is not int or not isinstance(item["operator"], str) or
                not isinstance(item["device"], str)):
                raise ValueError("invalid private provider override")
            route = (item["operator"], item["device"], item["slot"])
            if route not in routes or route in result:
                raise ValueError("unknown or duplicate private provider override route")
            if (not isinstance(item["header"], str) or not re.fullmatch(
                r"adapters/(?:[a-z0-9_]+/)*[a-z0-9_]+\.h", item["header"])
                or not isinstance(item["concrete"], str) or not re.fullmatch(
                    r"[A-Za-z_][A-Za-z_0-9]*(?:::[A-Za-z_][A-Za-z_0-9]*)+", item["concrete"])):
                raise ValueError("invalid private provider override source")
            original = root / "src" / routes[route]["header"]
            replacement = adapter_root / item["header"].removeprefix("adapters/")
            if (not re.fullmatch(r"(?:[a-z0-9_]+/)+[a-z0-9_]+\.h", routes[route]["header"]) or
                original.is_symlink() or replacement.is_symlink() or
                not replacement.resolve().is_relative_to(adapter_root) or
                hashlib.sha256(original.read_bytes()).hexdigest() != item["pinned_header_sha256"]):
                raise ValueError("private provider override differs from pinned source")
            result[route] = {**item, "replacement_sha256": hashlib.sha256(replacement.read_bytes()).hexdigest()}
    return result


def generate(
    manifest_path,
    output,
    devices,
    adapter_audit=None,
    rms_adapter_audit=None,
    fused_rms=False,
    fused_graph=False,
    *,
    compatibility_root=None,
    object_only_routes=(),
    nvidia_linear=False,
):
    if type(fused_rms) is not bool:
        raise ValueError("Fused RMS option must be a boolean")
    if type(fused_graph) is not bool:
        raise ValueError("Fused Graph option must be a boolean")
    if (
        fused_graph
        and hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        != FUSED_GRAPH_MANIFEST_SHA256
    ):
        raise ValueError("Fused Graph storage requires the audited pinned manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        fused_rms
        and manifest.get("revision") != "1ca4777610d77e9063fffdb975ab35da8466104d"
    ):
        raise ValueError("Fused RMS requires the pinned native source revision")
    if manifest.get("old_dispatch_imported") is not False:
        raise ValueError("Native migration must exclude the old dispatcher")
    chosen = [p for p in manifest["providers"] if p["device"] in devices]
    if nvidia_linear:
        if set(devices) != {"cpu"}:
            raise ValueError("The NVIDIA linear subset extends only the CPU inventory")
        linear = {"add", "gemm", "copy"}
        routes = [p for p in manifest["providers"] if p["device"] == "nvidia"
                  and p["operator"] in linear and p["slot"] == 0]
        if {p["operator"] for p in routes} != linear:
            raise ValueError("Incomplete pinned linear inventory")
        chosen.extend(routes)
    if not chosen:
        raise ValueError("No native providers selected")
    overrides = provider_overrides(manifest_path, manifest, compatibility_root)

    def route_id(provider):
        return f"{provider['device']}.{provider['operator']}.{provider['slot']}"

    object_only = set(object_only_routes)
    if not object_only.issubset(map(route_id, chosen)):
        raise ValueError("Unknown object-only native route")

    def fused(provider):
        if route_id(provider) in object_only:
            return False
        return (fused_rms and provider["operator"] == "rms_norm") or (
            fused_graph
            and (provider["device"], provider["operator"], provider["slot"])
            in FUSED_GRAPH_ROUTES
        )

    borrowed_add = add_adapter_enabled(adapter_audit, devices)
    borrowed_rms = rms_adapter_enabled(rms_adapter_audit, devices)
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
    if borrowed_rms or fused_rms:
        for device in devices:
            entries = [
                p
                for p in chosen
                if p["operator"] == "rms_norm" and p["device"] == device
            ]
            expected_header = (
                "native/cpu/ops/rms_norm/rms_norm.h"
                if device == "cpu"
                else "native/cuda/nvidia/ops/rms_norm/kernel.h"
            )
            if entries != [
                {
                    "operator": "rms_norm",
                    "cpp_name": "RmsNorm",
                    "device": device,
                    "slot": 0,
                    "header": expected_header,
                }
            ]:
                raise ValueError(
                    "Private RmsNorm adaptation requires the unchanged single original slot"
                )
    sources, symbols, direct_routes, seen = [], [], [], set()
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
        # Direct adapters register only the frozen overloads they implement.
        # Binding::add would also publish canonical views. Keep the physical
        # identity here, and leave any extra overloads to the concrete adapter.
        route = f"{device}_{op}_{slot}"
        direct_routes.append(
            f'constexpr char {route}_id[] = "lm.native.{device}.{op}.{slot}";\n'
            f"template<class Concrete, class... Extra> using {route} = "
            f"fixed_import::PinnedOverloads<{route}_id, {cls}, Concrete, "
            f"Device::Type::{DEVICES[device]}, {slot}, {cls}Overload0, Extra...>;"
        )
        # The fixed NVIDIA recipe instantiated CPU kernels in CUDA dispatch
        # units too. Keep its host frontend; CPU-only builds remain plain C++.
        suffix = ".cu" if device == "nvidia" or "nvidia" in devices else ".cc"
        filename = symbol + suffix
        concrete = f"Operator<{cls}, Device::Type::{DEVICES[device]}, {slot}>"
        if borrowed_add and op == "add":
            header = f"adapters/add/{device}_provider.h"
            concrete = "lm_add::Cpu" if device == "cpu" else "lm_add::Nvidia"
        if borrowed_rms and op == "rms_norm":
            header = f"adapters/rms_norm/{device}_provider.h"
            concrete = "lm_rms::Cpu" if device == "cpu" else "lm_rms::Nvidia"
        if (op, device, slot) in overrides:
            if (borrowed_add and op == "add") or (borrowed_rms and op == "rms_norm"):
                raise ValueError("conflicting private provider adaptations")
            replacement = overrides[(op, device, slot)]
            header, concrete = replacement["header"], replacement["concrete"]
        platform_prelude = (
            '#include "native/cuda/nvidia/data_type_.h"\n' if device == "nvidia" else ""
        )
        qualification = (
            "legacy_fused_object" if fused(provider) else "legacy_interface_only"
        )
        text = f'''// Generated from the pinned native source manifest; do not edit.
#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>
{platform_prelude}#include "{header}"
namespace infini::ops::sdk {{
INFINIOPS_INTERNAL void {symbol}(Registry& registry) {{
  compat::Binding<{cls}>::template add<{concrete}>(
      registry, "lm.native.{device}.{op}.{slot}", Device::Type::{DEVICES[device]}, {slot},
      compat::{qualification});
}}
}}
'''
        write_changed(output / filename, text)
        sources.append(filename)
        symbols.append(symbol)
    direct_header = "lm_direct_routes.h"
    write_changed(
        output / direct_header,
        "// Generated from the pinned native source manifest; do not edit.\n"
        "#pragma once\n"
        "#include <infini/ops/compat/generated.h>\n"
        "namespace infini::ops::compat::direct {\nnamespace {\n"
        + "\n".join(direct_routes)
        + "\n} // namespace\n} // namespace infini::ops::compat::direct\n",
    )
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
    storage_audit = "legacy-object-storage-audit.json"
    write_changed(
        output / storage_audit,
        json.dumps(
            {
                "version": 1,
                "enabled": fused_rms or (fused_graph and ("nvidia" in devices or nvidia_linear)),
                "fused_rms_requested": fused_rms,
                "fused_graph_requested": fused_graph,
                "borrowed_rms_execution": borrowed_rms,
                "scope": "private pinned RMS and eight NVIDIA Graph legacy Make storage routes",
                "source_manifest_sha256": hashlib.sha256(
                    manifest_path.read_bytes()
                ).hexdigest(),
                "physical_provider_count": len(chosen),
                "qualified_factory_routes": [
                    {
                        "operator": p["operator"],
                        "device": p["device"],
                        "slot": p["slot"],
                        "physical_provider_id": f"lm.native.{p['device']}.{p['operator']}.{p['slot']}",
                    }
                    for p in chosen
                    if fused(p)
                ],
                "modern_strict_views_have_factory": False,
                "off_and_missing_factory_preserve_object_only_fallback": True,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
    )
    override_audit = "provider-overrides-audit.json"
    write_changed(output / override_audit, json.dumps({
        "version": 1,
        "source_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "physical_routes_preserved": True,
        "overrides": [value for route, value in sorted(overrides.items()) if route[1] in devices],
    }, indent=2, sort_keys=True) + "\n")
    expected = set(sources) | {direct_header, "sources.cmake", storage_audit, override_audit, ".generated-files.json"}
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
    parser.add_argument("--compatibility-root", type=Path, help="Directory containing the legacy adapters tree")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--devices", choices=tuple(DEVICES), nargs="+", required=True)
    parser.add_argument("--add-adapter-audit", type=Path)
    parser.add_argument("--rms-adapter-audit", type=Path)
    parser.add_argument("--fused-rms", choices=("ON", "OFF"), default="OFF")
    parser.add_argument("--fused-graph", choices=("ON", "OFF"), default="OFF")
    parser.add_argument("--object-only-route", action="append", default=[])
    parser.add_argument("--nvidia-linear", action="store_true")
    args = parser.parse_args()
    print(
        generate(
            args.manifest,
            args.output,
            args.devices,
            args.add_adapter_audit,
            args.rms_adapter_audit,
            fused_rms=args.fused_rms == "ON",
            fused_graph=args.fused_graph == "ON",
            compatibility_root=args.compatibility_root,
            object_only_routes=args.object_only_route,
            nvidia_linear=args.nvidia_linear,
        )
    )
