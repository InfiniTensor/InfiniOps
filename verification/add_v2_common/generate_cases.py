"""Emit the installed AddV2 shared fixtures for a device consumer."""

import json
from pathlib import Path
import sys


def generate(tools, suite, output):
    sys.path.insert(0, tools)
    from generate_suites import attribute_literal, dimensions, numbers

    data = json.loads(suite.read_text(encoding="utf-8"))
    if data["contract"] != "infini.add@2:Tensor.Tensor.alpha.out" or not data["cases"]:
        raise ValueError("Expected public AddV2 cases")
    lines = []
    for row in data["cases"]:
        tensors = [row[name] for name in ("input", "other", "out")]
        fields = [numbers(tensor["values"]) for tensor in tensors]
        fields.append(numbers(row["out"]["expected"]))
        fields.extend(dimensions(tensor["shape"]) for tensor in tensors)
        fields.extend(dimensions(tensor.get("strides", [])) for tensor in tensors)
        alpha = attribute_literal("double", row["attributes"].get("alpha", 1.0))
        lines.append("run_case(context, testing::BinaryCase{" + ", ".join(fields) + "}, " + alpha + ");")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    generate(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
