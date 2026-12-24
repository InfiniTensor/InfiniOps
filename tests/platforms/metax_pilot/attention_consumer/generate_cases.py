"""Render shared LM fixtures for the MetaX native SDK consumer."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import struct
import sys


SUITES = {"Cache": "attention/reshape_and_cache_flash.json",
          "Rotary": "position/rotary_embedding.json",
          "Fill": "creation/fill.json",
          "Embedding": "indexing/embedding.json",
          "Softmax": "reduction/softmax.json"}
OPTIONS = {"Cache": "std::monostate", "Rotary": "RotaryOptions",
           "Fill": "FillOptions", "Embedding": "EmbeddingOptions", "Softmax": "SoftmaxOptions"}


def storage_bytes(dtype, values):
    if dtype == "bfloat16":
        result = bytearray()
        for value in values:
            bits, = struct.unpack("<I", struct.pack("<f", value))
            rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
            result.extend(struct.pack("<H", rounded))
        return result
    code = {"float64": "d", "float32": "f", "float16": "e", "int8": "b", "int32": "i", "int64": "q"}[dtype]
    if dtype in {"int8", "int32", "int64"}:
        values = [int(value) for value in values]
    return struct.pack(f"<{len(values)}{code}", *values)


def generate(source, output):
    sys.path.insert(0, str(source / "tools"))
    from generate_contracts import read_contract
    from generate_suites import (RULE_DTYPES, attribute_literal, check_tensor,
                                 dimensions, expand_tensor_values, read_suite, write_changed)

    def tensor(entry, writes, domains, tolerance=0.0):
        if entry is None:
            return "std::nullopt"
        check_tensor(entry, writes, domains)
        dtype = entry.get("dtype", "float32")
        initial = storage_bytes(dtype, expand_tensor_values(entry["values"]))
        expected = storage_bytes(dtype, expand_tensor_values(entry.get("expected", entry["values"])))
        return ("TensorFixture{DataType::" + RULE_DTYPES[dtype] + ", " + dimensions(entry["shape"])
                + ", " + dimensions(entry.get("strides", [])) + ", {"
                + ",".join(map(str, initial)) + "}, {" + ",".join(map(str, expected))
                + "}, " + str(tolerance) + "}")

    lines = ["const std::vector<Fixture> shared_cases{"]
    for kind, path in SUITES.items():
        spec = read_contract(source / "contracts" / path)
        suite = read_suite(source / "suites" / path)
        def tensors(case):
            entries = []
            for item in spec["tensors"]:
                value = case[item["name"]]
                if value is not None and item["access"] == "readwrite":
                    value = {**value, "expected": value.get("expected", value["values"])}
                tolerance = 1e-6 if kind == "Softmax" and item["name"] == "out" else 0.0
                entries.append(tensor(value, item["access"] != "read", spec["dtypes"], tolerance))
            return "{" + ",\n    ".join(entries) + "}"

        cases = suite["cases"]
        if kind == "Embedding":
            for case in cases:
                case["input"].setdefault("dtype", "int64")
        if kind in {"Fill", "Embedding"}:
            cases = deepcopy(cases)
            for dtype in ("float16", "bfloat16"):
                variant = deepcopy(cases[0])
                variant["name"] += "_" + dtype
                for name in ("weight", "out") if kind == "Embedding" else ("out",):
                    variant[name]["dtype"] = dtype
                cases.append(variant)

        for index, case in enumerate(cases):
            next_values = "{}"
            if index == 0 and kind in {"Cache", "Rotary"}:
                case = deepcopy(case)
                if kind == "Rotary":
                    # Add an identity row so only the live positions need to change.
                    cache = case["cos_sin_cache"]
                    half = cache["shape"][1] // 2
                    cache["values"] += [1] * half + [0] * half
                    cache["shape"][0] += 1
                live = deepcopy(case)
                if kind == "Cache":
                    live["slot_mapping"]["values"] = [-1] * live["slot_mapping"]["shape"][0]
                    outputs = ("key_cache", "value_cache")
                else:
                    live["positions"]["values"] = [case["cos_sin_cache"]["shape"][0] - 1]
                    outputs = ("query", "key")
                for name in outputs:
                    if live[name] is not None:
                        live[name]["expected"] = live[name]["values"]
                next_values = tensors(live)
            attrs = [attribute_literal(item["type"], case["attributes"].get(item["name"], item["default"]))
                     for item in spec["attributes"]]
            lines.append(f"  {{Kind::{kind}, {json.dumps(case['name'])}, " + tensors(case)
                         + f", {OPTIONS[kind]}{{" + ", ".join(attrs) + "}, " + next_values + "},")
    lines.append("};")
    write_changed(output, "\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(args.source, args.output)
