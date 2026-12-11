"""Adapt the installed recurrent delta cases to the independent consumer."""

import json
from pathlib import Path
import sys


def generate(tools, contract_path, suite_path, output):
    sys.path.insert(0, tools)
    from generate_suites import (
        RULE_DTYPES,
        attribute_literal,
        check_tensor,
        contract_key,
        dimensions,
        integer_tensor_values,
        load_catalog,
        read_json,
        tensor_values,
    )

    spec, = load_catalog([Path(contract_path)])
    suite = read_json(Path(suite_path))
    if suite["contract"] != contract_key(spec):
        raise ValueError("installed state suite and contract disagree")
    body = []
    for case in suite["cases"]:
        tensors = []
        for field in spec["tensors"]:
            entry = case[field["name"]]
            if entry is None and field.get("optional", False):
                tensors.append("testing::TensorCase{{}, {}, {}, {}, false}")
                continue
            writable = field["access"] != "read"
            check_tensor(entry, writable, spec["dtypes"])
            expected = entry["expected"] if writable else entry["values"]
            integer = "storage" in entry
            fields = [
                "{}" if integer else tensor_values(entry["values"]),
                "{}" if integer else tensor_values(expected),
                dimensions(entry["shape"]),
                dimensions(entry.get("strides", [])),
                "true", "DataType::" + RULE_DTYPES[entry["dtype"]],
                attribute_literal("float", entry.get("atol", 1e-6)),
            ]
            if integer:
                fields.extend(integer_tensor_values(value) for value in (entry["values"], expected))
            tensors.append("testing::TensorCase{" + ", ".join(fields) + "}")
        normalize = attribute_literal("bool", case["attributes"]["use_qk_l2norm"])
        body.append("    {" + json.dumps(case["name"]) + ", " + normalize + ", {"
                    + ",\n     ".join(tensors) + "}},\n")
    Path(output).write_text(
        "// Generated from the installed semantic suite.\n"
        "std::vector<Fixture> fixtures() {\n  return {\n"
        + "".join(body) + "  };\n}\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    generate(*sys.argv[1:])
