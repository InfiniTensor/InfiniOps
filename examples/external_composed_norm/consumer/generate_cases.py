"""Render the installed fused norm suite's float32 values for a CPU consumer."""

import json
from pathlib import Path
import sys


def array(values):
    return "{" + ", ".join(map(repr, values)) + "}"


def tensor(data):
    if data is None:
        return "{}"
    values = data["values"]
    return "{" + ", ".join(array(field) for field in (
        values, data.get("expected", values), data["shape"], data.get("strides", []),
    )) + "}"


def generate(source, output):
    suite = json.loads(source.read_text(encoding="utf-8"))
    if suite["contract"] != "infini.fused_add_rms_norm@1:InplaceResidual.OptionalWeight" or not suite["cases"]:
        raise ValueError("Expected the installed fused residual RMS suite")
    lines = ["static const Case cases[] = {"]
    for case in suite["cases"]:
        fields = [json.dumps(case["name"]), *(tensor(case[name]) for name in ("input", "residual", "weight")),
                  repr(float(case["attributes"]["epsilon"])) + "f"]
        lines.append("  {" + ", ".join(fields) + "},")
    lines.append("};")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    generate(Path(sys.argv[1]), Path(sys.argv[2]))
