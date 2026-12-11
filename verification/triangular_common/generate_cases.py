"""Generate installed-consumer invocations from a shared triangular mask suite."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from generate_suites import dimensions, numbers


def generate(suite, output):
    data = json.loads(suite.read_text(encoding="utf-8"))
    op = {"infini.triu@1:Tensor.out": "Triu", "infini.tril@1:Tensor.out": "Tril"}.get(data["contract"])
    if op is None or not data["cases"]:
        raise ValueError("Expected a shared triangular Tensor.out suite")
    lines = []
    for case in data["cases"]:
        inp, out = case["input"], case["out"]
        parts = [numbers(t["values"]) for t in (inp, out)] + [numbers(out["expected"])]
        parts += [dimensions(t["shape"]) for t in (inp, out)]
        parts += [dimensions(t.get("strides", [])) for t in (inp, out)]
        diagonal = int(case["attributes"]["diagonal"])
        lines.append(f"run_case<{op}, contracts::{op}>(context, testing::UnaryCase{{" +
                     ",".join(parts) + f"}}, {diagonal});")
    output.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(args.suite, args.output)
