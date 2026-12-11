"""Build native integer test inputs from the shared MoE alignment suite."""

import argparse
import json
from pathlib import Path


TENSORS = ("topk_ids", "expert_map", "sorted_token_ids", "experts_ids", "num_tokens_post_pad")


def cpp_vector(values):
    if not all(type(item) is int and -(1 << 31) <= item < (1 << 31) for item in values):
        raise ValueError("MoE alignment fixtures use int32 data")
    return "{" + ", ".join(map(str, values)) + "}"


def cpp_tensor(entry):
    if entry is None:
        return "TensorCase{{}, {}, {}, false}"
    if entry["dtype"] != "int32" or entry.get("strides"):
        raise ValueError("Expected contiguous int32 fixture storage")
    values = entry["values"]
    fields = [entry["shape"], values, entry.get("expected", values)]
    return "TensorCase{" + ", ".join(cpp_vector(field) for field in fields) + "}"


def generate(suite, output):
    data = json.loads(suite.read_text(encoding="utf-8"))
    if data["contract"] != "infini.moe_align_block_size@1:ExpertIds.OptionalMap.Blocks.out" or not data["cases"]:
        raise ValueError("Expected the shared MoE alignment suite")
    lines = []
    for case in data["cases"]:
        tensors = ", ".join(cpp_tensor(case[name]) for name in TENSORS)
        attrs = cpp_vector([case["attributes"]["num_experts"], case["attributes"]["block_size"]])
        lines.append(f'run_case(registry, context, {json.dumps(case["name"])}, {{{tensors}}}, {attrs});')
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(args.suite, args.output)
