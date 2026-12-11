"""Generate Copy cases from the installed public suite."""

import json
from pathlib import Path
import sys


def generate(tools, suite, output):
    sys.path.insert(0, tools)
    from generate_suites import attribute_literal, dimensions, numbers

    data = json.loads(suite.read_text(encoding="utf-8"))
    if data["contract"] != "infini.copy@1:Tensor.out" or not data["cases"]:
        raise ValueError("Expected public Copy cases")
    lines = []
    for row in data["cases"]:
        inp, out = row["input"], row["out"]
        fields = [numbers(inp["values"]), numbers(out["values"]), numbers(out["expected"])]
        fields.extend(dimensions(tensor["shape"]) for tensor in (inp, out))
        fields.extend(dimensions(tensor.get("strides", [])) for tensor in (inp, out))
        hint = attribute_literal("bool", row["attributes"].get("non_blocking", False))
        lines.append("run_case(context, rebound, testing::UnaryCase{" + ", ".join(fields)
                     + "}, " + hint + ");")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    generate(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
