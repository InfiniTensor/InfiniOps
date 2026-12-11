"""Emit consumer invocations from the installed public packed SiLU suite."""

import json
from pathlib import Path
import sys


def generate(tools, suite, output):
    sys.path.insert(0, tools)
    from generate_suites import dimensions, numbers

    data = json.loads(suite.read_text(encoding="utf-8"))
    if data["contract"] != "infini.silu_and_mul@1:PackedTensor.out" or not data["cases"]:
        raise ValueError("Expected public packed SiLU cases")
    lines = []
    for entry in data["cases"]:
        source, target = entry["input"], entry["out"]
        fields = [numbers(source["values"]), numbers(target["values"]), numbers(target["expected"])]
        fields += [dimensions(tensor["shape"]) for tensor in (source, target)]
        fields += [dimensions(tensor.get("strides", [])) for tensor in (source, target)]
        lines.append("run_case(context, testing::UnaryCase{" + ", ".join(fields) + "});")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    generate(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
