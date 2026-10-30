#!/usr/bin/env python3
"""Compile a strict binary-broadcast catalog (zero or one double attribute).

This is a deliberately bounded type/rule subset, not the complete LM schema.
Public identities, generated names and package default policies must be unique.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_object
    )


def contract_key(spec):
    return f"{spec['id']}@{spec['version']}:{spec['overload']}"


def read_contract(path):
    spec = read_json(path)
    expected = {
        "id",
        "version",
        "cpp_name",
        "functional_name",
        "overload",
        "tensors",
        "attributes",
        "rule",
        "dtypes",
        "devices",
        "strides",
        "output_aliasing",
        "semantics",
        "limits",
    }
    if not isinstance(spec, dict) or set(spec) != expected:
        raise ValueError("unknown or missing contract fields")
    if type(spec["version"]) is not int or spec["version"] < 1:
        raise ValueError("invalid contract version")
    if not isinstance(spec["id"], str) or not re.fullmatch(
        r"[A-Za-z_][A-Za-z_0-9.]*", spec["id"]
    ):
        raise ValueError("invalid contract ID")
    if not isinstance(spec["overload"], str) or not re.fullmatch(
        r"[A-Za-z_0-9.]+", spec["overload"]
    ):
        raise ValueError("invalid overload ID")
    if (
        not isinstance(spec["tensors"], list)
        or len(spec["tensors"]) != 3
        or not isinstance(spec["attributes"], list)
        or len(spec["attributes"]) > 1
    ):
        raise ValueError(
            "binary contracts require three tensors and zero or one attribute"
        )
    for tensor in spec["tensors"]:
        if not isinstance(tensor, dict) or set(tensor) != {"name", "access"}:
            raise ValueError("unsupported tensor fields")
    for attr in spec["attributes"]:
        if (
            not isinstance(attr, dict)
            or set(attr) != {"name", "type", "default"}
            or attr["type"] != "double"
        ):
            raise ValueError("unsupported attribute type or fields")
        if (
            type(attr["default"]) not in (float, int)
            or not math.isfinite(attr["default"])
            or abs(attr["default"]) > 3.4028234663852886e38
        ):
            raise ValueError("attribute default is outside finite float32 range")
    if (
        spec["rule"] != "binary_broadcast"
        or spec["dtypes"] != ["float32"]
        or spec["devices"] != ["cpu"]
        or spec["strides"] != "nonnegative"
        or spec["output_aliasing"] != "disjoint"
        or [x["access"] for x in spec["tensors"]] != ["read", "read", "write"]
    ):
        raise ValueError("contract uses a rule or type outside the supported subset")
    reserved = set(
        "alignas alignof and and_eq asm auto bitand bitor bool break case catch char char16_t char32_t class compl const constexpr const_cast continue decltype default delete do double dynamic_cast else enum explicit export extern false float for friend goto if inline int long mutable namespace new noexcept not not_eq nullptr operator or or_eq private protected public register reinterpret_cast return short signed sizeof static static_assert static_cast struct switch template this thread_local throw true try typedef typeid typename union unsigned using virtual void volatile wchar_t while xor xor_eq all".split()
    )
    names = [
        spec["cpp_name"],
        spec["functional_name"],
        *[t["name"] for t in spec["tensors"]],
        *[a["name"] for a in spec["attributes"]],
    ]
    if any(
        not isinstance(name, str)
        or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name)
        or name in reserved
        for name in names
    ):
        raise ValueError("invalid or reserved C++ identifier")
    arguments = [x["name"] for x in spec["tensors"] + spec["attributes"]]
    if len(set(arguments)) != len(arguments):
        raise ValueError("duplicate argument name")
    if not isinstance(spec["semantics"], str) or not isinstance(spec["limits"], str):
        raise ValueError("semantics and limits must be strings")
    return spec


def write_changed(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


def emit(spec, source_name, output):
    canonical = json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    cls, fn = spec["cpp_name"], spec["functional_name"]
    names = [x["name"] for x in spec["tensors"]]
    first, second, out = names
    attr = spec["attributes"][0] if spec["attributes"] else None
    fields = f"double {attr['name']} = {float(attr['default'])!r};" if attr else ""
    equals = f"{attr['name']} == rhs.{attr['name']}" if attr else "true"
    rhs = "rhs" if attr else "/*rhs*/"
    scalar = f"attrs.{attr['name']}" if attr else "1.0"
    attrs_param = "attrs" if attr else "/*attrs*/"
    params = ", ".join(f"Tensor {name}" for name in names)
    metadata = ", ".join(f"TensorMetadata(args.{name})" for name in names)
    text = f'''// Generated from {source_name}; do not edit. Contract SHA256: {digest}
#pragma once
#include <infini/ops/provider_sdk.h>
namespace infini::ops::contracts {{
struct {cls} {{
  inline static constexpr const char* id = {json.dumps(spec["id"])};
  inline static constexpr const char* overload = {json.dumps(spec["overload"])};
  inline static constexpr unsigned version = {spec["version"]};
  inline static constexpr const char* key = {json.dumps(contract_key(spec))};
  inline static constexpr const char* hash = "{digest}";
  struct Attrs {{
    {fields}
    bool operator==(const Attrs& {rhs}) const {{ return {equals}; }}
  }};
  struct Args {{ {" ".join(f"Tensor {name};" for name in names)} }};
  using Metadata = std::array<TensorMetadata, 3>;
  static Metadata metadata(const Args& args) {{ return {{{metadata}}}; }}
  static Support validate(const Context& ctx, const Args& args,
                          const Attrs& {attrs_param}, bool execution) {{
    return detail::validate_binary_broadcast_f32(ctx, args.{first}, args.{second},
                                                args.{out}, {scalar}, execution);
  }}
}};
}} // namespace infini::ops::contracts
namespace infini::ops::functional {{
using {cls}Attrs = contracts::{cls}::Attrs;
using {cls}Plan = sdk::Plan<contracts::{cls}>;
inline {cls}Plan prepare_{fn}(const Context& ctx, {params},
                              {cls}Attrs attrs = {{}}, const Policy& policy = {{}}) {{
  return sdk::global_registry().prepare<contracts::{cls}>(ctx, {{{", ".join(names)}}}, attrs, policy);
}}
inline void {fn}(const Context& ctx, {params},
                 {cls}Attrs attrs = {{}}, const Policy& policy = {{}}) {{
  auto plan = prepare_{fn}(ctx, {", ".join(names)}, attrs, policy);
  plan.call(ctx, {{{", ".join(names)}}});
}}
}} // namespace infini::ops::functional
'''
    write_changed(output / f"{fn}.h", text)
    write_changed(output / f"{fn}.contract.json", canonical + "\n")


def generate(path, output):
    spec = read_contract(path)
    emit(spec, Path(path).name, Path(output))
    return spec


def load_catalog(paths):
    specs = [read_contract(path) for path in paths]
    for field, values in (
        ("identity", [contract_key(s) for s in specs]),
        ("C++ name", [s["cpp_name"] for s in specs]),
        ("functional name", [s["functional_name"] for s in specs]),
    ):
        if len(set(values)) != len(values):
            raise ValueError(f"duplicate catalog {field}")
    return specs


def generate_catalog(paths, output, defaults, catalog_source):
    specs = load_catalog(paths)
    policies = {}
    for path in defaults:
        package = read_json(path)
        if (
            set(package) != {"name", "defaults"}
            or not isinstance(package["name"], str)
            or not isinstance(package["defaults"], dict)
        ):
            raise ValueError("unsupported package default policy")
        for key, provider in package["defaults"].items():
            if key in policies:
                raise ValueError("duplicate package default policy")
            if (
                key not in {contract_key(s) for s in specs}
                or not isinstance(provider, str)
                or not provider
            ):
                raise ValueError(
                    "default refers to unknown contract or invalid provider"
                )
            policies[key] = provider
    for path, spec in zip(paths, specs):
        emit(spec, Path(path).name, output)
    names = sorted(spec["functional_name"] for spec in specs)
    write_changed(
        output / "all.h",
        "#pragma once\n"
        + "".join(f"#include <infini/ops/contracts/{name}.h>\n" for name in names),
    )
    lines = "\n".join(
        f"  registry.set_default({json.dumps(key)}, {json.dumps(provider)});"
        for key, provider in sorted(policies.items())
    )
    write_changed(
        catalog_source,
        "#include <infini/ops/provider_sdk.h>\nnamespace infini::ops::sdk {\nINFINIOPS_INTERNAL void apply_assembled_defaults(Registry& registry) {\n  (void)registry;\n"
        + lines
        + "\n}\n}\n",
    )
    manifest = output / ".generated-files.json"
    current = ["all.h"] + [
        f"{name}{suffix}" for name in names for suffix in (".h", ".contract.json")
    ]
    if manifest.exists():
        for old in read_json(manifest):
            if Path(old).name != old:
                raise ValueError("invalid generated manifest path")
            if old not in current:
                (output / old).unlink(missing_ok=True)
    write_changed(manifest, json.dumps(current) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--defaults", type=Path, nargs="*", default=[])
    parser.add_argument("--catalog-source", type=Path)
    args = parser.parse_args()
    if args.catalog_source:
        generate_catalog(args.contract, args.output, args.defaults, args.catalog_source)
    elif len(args.contract) == 1:
        generate(args.contract[0], args.output)
    else:
        parser.error("multiple contracts require --catalog-source")
