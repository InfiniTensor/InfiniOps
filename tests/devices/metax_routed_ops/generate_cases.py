"""Generate MACA tests from the public MoE, INT8, state and LayerNorm fixtures."""

import argparse
import copy
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from generate_contracts import read_contract
from generate_suites import (
    RULE_DTYPES,
    read_suite,
    attribute_literal,
    dimensions,
    expand_tensor_values,
    integer_tensor_values,
    tensor_values,
)

INTEGER_BITS = {"int8": 8, "int32": 32, "int64": 64}


def blocked_prefill(base):
    """Repeat independent tokens and rebuild their alignment metadata."""
    case = copy.deepcopy(base)
    case["name"] += "_blocked"
    for name in ("hidden", "output", "weights", "ids"):
        tensor = case[name]
        tensor["shape"][0] *= 3
        tensor["values"] *= 3
        if "expected" in tensor:
            tensor["expected"] *= 3
    ids = case["ids"]["values"]
    expert_count = case["w13"]["shape"][0]
    block = case["attributes"]["block_size"]
    pairs = len(ids)
    sorted_ids, experts = [], []
    for expert in range(expert_count):
        positions = [i for i, value in enumerate(ids) if value == expert]
        count = (len(positions) + block - 1) // block
        sorted_ids.extend(positions + [pairs] * (count * block - len(positions)))
        experts.extend([expert] * count)
    capacity = pairs * block if pairs < expert_count else pairs + expert_count * (block - 1)
    expert_capacity = (capacity + block - 1) // block
    case["total"]["values"] = [len(sorted_ids)]
    case["sorted"].update(shape=[capacity], values=sorted_ids + [pairs] * (capacity - len(sorted_ids)))
    case["experts"].update(shape=[expert_capacity], values=experts + [-1] * (expert_capacity - len(experts)))
    return case


def with_dtype(base, operand, dtype):
    case = copy.deepcopy(base)
    case["name"] += "_" + dtype
    case[operand]["dtype"] = dtype
    return case


def add_legacy_recurrent_expected(case):
    """Project the legacy invalid-slot zeroing onto the shared state case."""
    out = case["out"]
    batch, tokens, heads, dimension = out["shape"]
    if tokens != 1:
        raise ValueError("Expected a single-token recurrent fixture")
    pool = case["initial_state"]["shape"][0]
    initial = case["initial_state_indices"]
    final = case["final_state_indices"]
    reads = expand_tensor_values(initial["values"]) if initial else list(range(batch))
    writes = expand_tensor_values(final["values"]) if final else None
    batch_stride, _, head_stride, value_stride = out.get("strides") or [
        math.prod(out["shape"][i + 1:]) for i in range(4)
    ]
    expected = list(expand_tensor_values(out["expected"]))
    for row, read in enumerate(reads):
        if 0 <= read < pool and (writes is None or 0 <= writes[row] < pool):
            continue
        for head in range(heads):
            for value in range(dimension):
                expected[row * batch_stride + head * head_stride + value * value_stride] = 0
    out["legacy_expected"] = expected


def recurrent_logical_subgroups():
    """Give every logical value row a distinct result across a full physical wave."""
    dimension = 64
    state_cells = dimension * dimension
    data_shape = [1, 1, 1, dimension]
    state_shape = [1, 1, dimension, dimension]
    values = [(row + 1) / 128 for row in range(dimension)]
    basis = {"count": dimension, "fill": 0.0, "updates": [[16, 1.0], [48, 1.0]]}
    zeros = {"count": state_cells, "fill": 0.0, "updates": []}
    result = {"count": state_cells, "fill": 0.0, "updates": [
        [row * dimension + lane, value]
        for row, value in enumerate(values) for lane in (16, 48)
    ]}
    return {
        "name": "fp32_every_logical_subgroup_distinct",
        "attributes": {"use_qk_l2norm": False},
        "q": {"shape": data_shape, "values": basis},
        "k": {"shape": data_shape, "values": basis},
        "v": {"shape": data_shape, "values": values},
        "g": {"shape": [1, 1, 1], "values": [0.0]},
        "beta": {"shape": [1, 1, 1], "values": [1.0]},
        "initial_state": {"shape": state_shape, "values": zeros, "expected": zeros},
        "initial_state_indices": None,
        "final_state_indices": None,
        "out": {"shape": data_shape, "values": [-7.0] * dimension,
                "expected": [value / 4 for value in values]},
        "final_state": {"shape": state_shape, "values": {"count": state_cells, "fill": -7.0, "updates": []},
                        "expected": result},
    }


def emit_tensor(spec, value):
    if value is None:
        if not spec.get("optional"):
            raise ValueError(f"Missing tensor {spec['name']}")
        return "Fixture{}"
    dtype = value.get("dtype", "float32")
    if dtype not in ("float16", "bfloat16", "float32", "float64", *INTEGER_BITS):
        raise ValueError(f"Unsupported MACA fixture representation for {spec['name']}")
    writable = spec["access"] != "read"
    initial = value["values"]
    expected = value["expected"] if writable else initial
    bits = INTEGER_BITS.get(dtype)
    integer_fields = ["{}", "{}"]
    if bits:
        integer_fields.clear()
        lower, upper = -(1 << (bits - 1)), 1 << (bits - 1)
        for entries in (initial, expected):
            values = expand_tensor_values(entries)
            if any(type(item) is not int or not lower <= item < upper for item in values):
                raise ValueError(f"{spec['name']} fixture exceeds exact {dtype} storage")
            integer_fields.append(integer_tensor_values(entries))
    fields = (
        f"DataType::{RULE_DTYPES[dtype]}", dimensions(value["shape"]), dimensions(value.get("strides", [])),
        "{}" if bits else tensor_values(initial), "{}" if bits else tensor_values(expected),
        attribute_literal("float", value.get("atol", 1e-6)), "true" if writable else "false",
        *integer_fields,
        tensor_values(value["legacy_expected"]) if "legacy_expected" in value else "{}",
    )
    return "Fixture{" + ", ".join(fields) + "}"


def generate(output, state=False, vision=False, resize=False, mrope=False):
    lines = []
    operators = ["moe/moe_fused_dense", "quantization/per_channel_quant_i8", "quantization/i8_gemm"]
    if state:
        operators.extend(("sequence/causal_conv1d", "sequence/fused_gated_delta_net_gating",
                          "sequence/chunk_gated_delta_rule", "sequence/recurrent_gated_delta_rule",
                          "sequence/selective_scan"))
    if vision:
        operators.append("normalization/layer_norm")
    if resize:
        operators.append("spatial/resize_bilinear2d")
    if mrope:
        operators.append("position/mrope")
    for relative in operators:
        contract_path = ROOT / "contracts" / f"{relative}.json"
        suite_path = ROOT / "suites" / f"{relative}.json"
        spec = read_contract(contract_path)
        suite = read_suite(suite_path)
        if suite["contract"] != f"{spec['id']}@{spec['version']}:{spec['overload']}":
            raise ValueError(f"Fixture contract mismatch in {suite_path}")
        cases = suite["cases"]
        if spec["cpp_name"] == "MoeFusedDense":
            cases.append(blocked_prefill(next(c for c in cases if c["name"] == "float16_prefill")))
        elif spec["cpp_name"] in ("PerChannelQuantI8", "I8Gemm"):
            operand = "x" if spec["cpp_name"] == "PerChannelQuantI8" else "c"
            for case in list(cases):
                if case.get("bias") is None:
                    cases.extend(with_dtype(case, operand, dtype) for dtype in ("float16", "bfloat16"))
        elif spec["cpp_name"] == "RecurrentGatedDeltaRule":
            for case in cases:
                add_legacy_recurrent_expected(case)
            cases.append(recurrent_logical_subgroups())
        elif spec["cpp_name"] in ("LayerNorm", "Mrope"):
            storage_types = ("float16", "bfloat16")
            if spec["cpp_name"] == "Mrope":
                storage_types += ("float64",)
            for case in list(cases):
                for dtype in storage_types:
                    converted = copy.deepcopy(case)
                    converted["name"] += "_" + dtype
                    for argument in spec["tensors"]:
                        tensor = converted[argument["name"]]
                        if tensor is not None and tensor.get("dtype", "float32") not in INTEGER_BITS:
                            tensor["dtype"] = dtype
                    cases.append(converted)
        cls = spec["cpp_name"]
        mapping = {
            "ResizeBilinear2d": "UpsampleBilinear2dToResizeBilinear2d",
            "SelectiveScan": "MambaSelectiveScanToSelectiveScan",
        }.get(cls, cls)
        bindings = ", ".join(("" if t.get("optional") else "*") + f"views[{i}]"
                             for i, t in enumerate(spec["tensors"]))
        for case in cases:
            tensors = ", ".join(emit_tensor(t, case[t["name"]]) for t in spec["tensors"])
            attrs = ", ".join(attribute_literal(a["type"], case["attributes"].get(a["name"], a["default"]))
                              for a in spec["attributes"])
            lines.append(f'run_case<compat::{mapping}CanonicalMapping>(registry, context, {json.dumps(case["name"])}, '
                         f'{{{tensors}}}, {{{attrs}}}, [](const auto &views) {{ return contracts::{cls}::Args{{{bindings}}}; }});')
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--state", action="store_true")
    parser.add_argument("--vision", action="store_true")
    parser.add_argument("--resize", action="store_true")
    parser.add_argument("--mrope", action="store_true")
    args = parser.parse_args()
    generate(args.output, args.state, args.vision, args.resize, args.mrope)
