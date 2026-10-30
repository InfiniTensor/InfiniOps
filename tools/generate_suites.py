#!/usr/bin/env python3
"""Generate shared calls from independent contract-owned data/goldens."""

import argparse
import json
import math
from pathlib import Path

from generate_contracts import contract_key, load_catalog, read_json, write_changed


def numbers(values):
    if not isinstance(values, list) or any(
        type(v) not in (int, float)
        or not math.isfinite(v)
        or abs(v) > 3.4028234663852886e38
        for v in values
    ):
        raise ValueError("suite data must be finite float32-range numbers")
    return "{" + ",".join(repr(float(v)) + "f" for v in values) + "}"


def dimensions(values):
    if not isinstance(values, list) or any(
        type(v) is not int or v < 0 or v > 1000000 for v in values
    ):
        raise ValueError(
            "suite dimensions/strides must be bounded nonnegative integers"
        )
    return "{" + ",".join(str(v) for v in values) + "}"


def check_tensor(value, output=False):
    required = {"values", "shape"} | ({"expected"} if output else set())
    if (
        not isinstance(value, dict)
        or not required <= set(value)
        or set(value) - required - {"strides"}
    ):
        raise ValueError("invalid public suite tensor")
    numbers(value["values"])
    dimensions(value["shape"])
    strides = value.get("strides", [])
    dimensions(strides)
    if strides and len(strides) != len(value["shape"]):
        raise ValueError("invalid suite strides")
    if not strides:
        strides = [1] * len(value["shape"])
        for i in range(len(strides) - 2, -1, -1):
            strides[i] = strides[i + 1] * value["shape"][i + 1]
    span = (
        0
        if 0 in value["shape"]
        else 1 + sum((d - 1) * s for d, s in zip(value["shape"], strides))
    )
    if span > len(value["values"]):
        raise ValueError("suite allocation is smaller than its strided span")
    if output:
        numbers(value["expected"])
        if len(value["expected"]) != len(value["values"]):
            raise ValueError("golden cardinality mismatch")


def generate(contracts, suites, output, suite_output_dir=None):
    specs = {contract_key(s): s for s in load_catalog(contracts)}
    covered = set()
    emitted = []
    seen = set()
    count = 0
    merged = {}
    for path in suites:
        suite = read_json(path)
        if not isinstance(suite, dict) or set(suite) != {"contract", "cases"}:
            raise ValueError("invalid public suite fields")
        key = suite["contract"]
        if key not in specs:
            raise ValueError("suite references unknown contract")
        if not isinstance(suite["cases"], list) or not suite["cases"]:
            raise ValueError("empty public suite")
        spec = specs[key]
        covered.add(key)
        merged.setdefault(key, []).extend(suite["cases"])
        for case in suite["cases"]:
            if set(case) != {
                "name",
                "input",
                "other",
                "out",
                "attributes",
            } or not isinstance(case["name"], str):
                raise ValueError("invalid public case fields")
            if (key, case["name"]) in seen:
                raise ValueError("duplicate public case")
            seen.add((key, case["name"]))
            for name in ("input", "other", "out"):
                check_tensor(case[name], name == "out")
            attrs = case["attributes"]
            if not isinstance(attrs, dict) or set(attrs) - {
                a["name"] for a in spec["attributes"]
            }:
                raise ValueError("unknown suite attribute")
            attr_values = [
                attrs.get(a["name"], a["default"]) for a in spec["attributes"]
            ]
            numbers(attr_values)
            attr_literal = "{" + ",".join(repr(float(v)) for v in attr_values) + "}"
            a, b, out = case["input"], case["other"], case["out"]
            components = [numbers(t["values"]) for t in (a, b, out)] + [
                numbers(out["expected"])
            ]
            components += [dimensions(t["shape"]) for t in (a, b, out)]
            components += [dimensions(t.get("strides", [])) for t in (a, b, out)]
            cls, fn = spec["cpp_name"], spec["functional_name"]
            emitted.append(f"""    testing::run_binary_case<contracts::{cls}>(registry,
      testing::BinaryCase{{{",".join(components)}}}, {attr_literal},
      [](const Context& ctx, Tensor a, Tensor b, Tensor out, contracts::{cls}::Attrs attrs) {{
        functional::{fn}(ctx,a,b,out,attrs);
      }});""")
            count += 1
    if covered != set(specs):
        raise ValueError("every selected contract requires a nonempty public suite")
    if suite_output_dir:
        current = []
        for key, cases in merged.items():
            name = specs[key]["functional_name"] + ".json"
            current.append(name)
            write_changed(
                suite_output_dir / name,
                json.dumps({"contract": key, "cases": cases}, sort_keys=True, indent=2)
                + "\n",
            )
        manifest = suite_output_dir / ".generated-files.json"
        if manifest.exists():
            for old in read_json(manifest):
                if Path(old).name != old:
                    raise ValueError("invalid suite generation manifest")
                if old not in current:
                    (suite_output_dir / old).unlink(missing_ok=True)
        write_changed(manifest, json.dumps(current) + "\n")
    write_changed(
        output,
        "#include <infini/ops/functional.h>\n#include <infini/ops/testing/binary_suite.h>\n#include <iostream>\nint main() {\n  try {\n    using namespace infini::ops;\n    const auto& registry=sdk::global_registry();\n"
        + "\n".join(emitted)
        + f'\n    std::cout << "PASS public_suites={len(covered)} cases={count}\\n";\n    return 0;\n  }} catch(const std::exception& error) {{ std::cerr << error.what() << "\\n"; return 1; }}\n}}\n',
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--contracts", type=Path, nargs="+", required=True)
    parser.add_argument("--suites", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite-output-dir", type=Path)
    args = parser.parse_args()
    generate(args.contracts, args.suites, args.output, args.suite_output_dir)
