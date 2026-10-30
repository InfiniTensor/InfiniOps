#!/usr/bin/env python3
"""Strict S1 contract compiler. Output lives in the build/install tree only.

S1 supports the binary_broadcast rule with two read tensors, one out tensor,
and one double attribute. Unknown rules/types fail rather than emitting stubs.
The formula lives in the contract and is implemented independently by providers.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re


def generate(path: Path, output: Path):
    spec = json.loads(path.read_text(encoding="utf-8"))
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
    if set(spec) != expected:
        raise ValueError("unknown or missing contract fields")
    if (
        not isinstance(spec["version"], int)
        or isinstance(spec["version"], bool)
        or spec["version"] < 1
    ):
        raise ValueError("invalid contract version")
    for value in (
        spec["cpp_name"],
        spec["functional_name"],
        *[t["name"] for t in spec["tensors"]],
        *[a["name"] for a in spec["attributes"]],
    ):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", value):
            raise ValueError("invalid C++ identifier")
    if (
        spec["rule"] != "binary_broadcast"
        or spec["dtypes"] != ["float32"]
        or spec["devices"] != ["cpu"]
        or spec["strides"] != "nonnegative"
        or spec["output_aliasing"] != "disjoint"
        or [x["access"] for x in spec["tensors"]] != ["read", "read", "write"]
        or len(spec["attributes"]) != 1
        or spec["attributes"][0]["type"] != "double"
    ):
        raise ValueError("contract uses a rule or type outside S1")
    names = [x["name"] for x in spec["tensors"]]
    attr = spec["attributes"][0]
    if len(set(names + [attr["name"]])) != 4:
        raise ValueError("duplicate argument name")
    if not isinstance(attr["default"], (int, float)) or isinstance(
        attr["default"], bool
    ):
        raise ValueError("invalid attribute default")
    canonical = json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    cls, fn, a = spec["cpp_name"], spec["functional_name"], attr["name"]
    first, second, out = names
    params = ", ".join(f"Tensor {name}" for name in names)
    metadata = ", ".join(f"TensorMetadata(args.{name})" for name in names)
    text = f'''// Generated from {path.name}; do not edit. Contract SHA256: {digest}
#pragma once
#include <infini/ops/provider_sdk.h>
namespace infini::ops::contracts {{
struct {cls} {{
  inline static constexpr const char* id = {json.dumps(spec["id"])};
  inline static constexpr const char* overload = {json.dumps(spec["overload"])};
  inline static constexpr unsigned version = {spec["version"]};
  inline static constexpr const char* hash = "{digest}";
  struct Attrs {{
    double {a} = {repr(float(attr["default"]))};
    bool operator==(const Attrs& rhs) const {{ return {a} == rhs.{a}; }}
  }};
  struct Args {{ {" ".join(f"Tensor {name};" for name in names)} }};
  using Metadata = std::array<TensorMetadata, {len(names)}>;
  static Metadata metadata(const Args& args) {{ return {{{metadata}}}; }}
  static Support validate(const Context& ctx, const Args& args,
                          const Attrs& attrs, bool execution) {{
    return detail::validate_binary_broadcast_f32(ctx, args.{first}, args.{second},
                                                args.{out}, attrs.{a}, execution);
  }}
}};
}}  // namespace infini::ops::contracts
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
}}  // namespace infini::ops::functional
'''
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{fn}.h").write_text(text, encoding="utf-8")
    (output / f"{fn}.contract.json").write_text(canonical + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.contract, args.output)
