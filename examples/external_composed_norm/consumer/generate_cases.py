"""Render FP32 fixtures and preserve unsupported dtypes for admission tests."""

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
    types = {"float32": "kFloat32", "float16": "kFloat16", "bfloat16": "kBFloat16"}
    executable = 0
    for case in suite["cases"]:
        tensors = [case[name] for name in ("input", "residual", "weight")]
        dtypes = {t.get("dtype", "float32") for t in tensors if t is not None}
        if len(dtypes) != 1 or not dtypes.issubset(types):
            raise ValueError("Unsupported fixture dtype combination")
        dtype = dtypes.pop()
        executable += dtype == "float32"
        fields = [json.dumps(case["name"]), "DataType::" + types[dtype], *(tensor(t) for t in tensors),
                  repr(float(case["attributes"]["epsilon"])) + "f"]
        lines.append("  {" + ", ".join(fields) + "},")
    if not executable:
        raise ValueError("No executable FP32 fixtures")
    lines.append("};")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    generate(Path(sys.argv[1]), Path(sys.argv[2]))
