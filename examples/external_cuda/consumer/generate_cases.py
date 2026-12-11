"""Transport installed shared RMS goldens; never create provider-derived goldens."""

import json
from pathlib import Path
import sys


def generate(source, output):
    suite = json.loads(source.read_text(encoding="utf-8"))
    if (
        suite["contract"] != "infini.rms_norm@1:Tensor.weight.eps.out"
        or not suite["cases"]
    ):
        raise ValueError("nonempty canonical RMS suite required")
    lines = [
        "#pragma once",
        "#include <infini/ops/testing/rms_norm_suite.h>",
        "struct SharedCase { const char *name; infini::ops::testing::RmsNormCase data; float eps; };",
        "inline std::vector<SharedCase> shared_cases() { return {",
    ]
    for case in suite["cases"]:
        fields = [case[k]["values"] for k in ("input", "weight", "out")]
        fields += [case["out"]["expected"]]
        fields += [case[k]["shape"] for k in ("input", "weight", "out")]
        fields += [case[k].get("strides", []) for k in ("input", "weight", "out")]
        arrays = ["{" + ",".join(repr(x) for x in values) + "}" for values in fields]
        lines.append(
            "{"
            + json.dumps(case["name"])
            + ",{"
            + ",".join(arrays)
            + "},"
            + repr(float(case["attributes"]["eps"]))
            + "f},"
        )
    lines += ["}; }"]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    generate(Path(sys.argv[1]), Path(sys.argv[2]))
