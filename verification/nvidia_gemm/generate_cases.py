"""Emit GEMM inputs from the installed fixture set."""

import json
from pathlib import Path
import sys


def generate(tools, suite, output):
    sys.path.insert(0, tools)
    from generate_suites import attribute_literal, dimensions, numbers

    data = json.loads(suite.read_text(encoding="utf-8"))
    if data["contract"] != "infini.gemm@1:Matrix.Matrix.out" or not data["cases"]:
        raise ValueError("Expected public GEMM cases")
    body = []
    for row in data["cases"]:
        matrices = [row[key] for key in ("a", "b", "y")]
        fields = [numbers(matrix["values"]) for matrix in matrices]
        fields.append(numbers(row["y"]["expected"]))
        fields.extend(dimensions(matrix["shape"]) for matrix in matrices)
        fields.extend(dimensions(matrix.get("strides", [])) for matrix in matrices)
        signature = {"alpha": "std::optional<float>", "trans_a": "std::optional<int>",
                     "trans_b": "std::optional<int>", "full_fp32": "bool"}
        attributes = [
            attribute_literal(kind, row["attributes"].get(key, False if kind == "bool" else None))
            for key, kind in signature.items()
        ]
        body.append("run_case(context, testing::BinaryCase{" + ", ".join(fields)
                    + "}, {" + ", ".join(attributes) + "});")
    output.write_text("\n".join(body) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    generate(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
