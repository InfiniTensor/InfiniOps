#!/usr/bin/env python3
"""Generate compact, independent state-pool data/goldens; never call a provider.

The shared TensorCases runner executes the same installed data for every selected
provider. Sparse encoding is only static data, with no executable expressions.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import struct


def cast(value, dtype):
    if dtype == "float16":
        return struct.unpack("e", struct.pack("e", value))[0]
    value = struct.unpack("f", struct.pack("f", value))[0]
    if dtype == "bfloat16":
        bits = struct.unpack("I", struct.pack("f", value))[0]
        bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
        return struct.unpack("f", struct.pack("I", bits))[0]
    return value


def compact(values):
    fill = Counter(values).most_common(1)[0][0] if values else 0
    return {"count": len(values), "fill": fill,
            "updates": [[i, x] for i, x in enumerate(values) if x != fill]}


def tensor(values, shape, dtype="float32", expected=None, strides=None, atol=1e-6):
    values = [cast(x, dtype) if dtype in ("float16", "bfloat16", "float32") else x for x in values]
    # Explicit nonzero outer strides keep empty writable views valid for the
    # fixed base classes' debug assertions as well as the public zero-work rule.
    if strides is None and 0 in shape:
        strides = [1] * len(shape)
        for i in range(len(shape) - 2, -1, -1):
            strides[i] = strides[i + 1] * max(1, shape[i + 1])
    if strides and values:
        span = 1 + sum((d - 1) * s for d, s in zip(shape, strides))
        initial = [-99.0] * (span + 2)
        golden = initial.copy()
        for i, value in enumerate(values):
            rest, offset = i, 0
            for dim, stride in zip(reversed(shape), reversed(strides)):
                offset += (rest % dim) * stride
                rest //= dim
            initial[offset] = value
            golden[offset] = expected[i] if expected is not None else value
        values = initial
        if expected is not None:
            expected = golden
    result = {"values": compact(values), "shape": shape, "dtype": dtype}
    if strides is not None:
        result["strides"] = strides
    if expected is not None:
        result.update(expected=compact(expected), atol=atol)
    return result


def suite(operator, cases, workspace=False):
    component = {"header": "infini/ops/testing/tensor_cases.h", "fixture": "testing::TensorCases",
                 "runner": "testing::run_nvidia_tensor_cases", "device": "nvidia", "format": "tensor_cases"}
    if workspace:
        component["context_setup"] = "testing::provide_nvidia_test_workspace"
    return {"contract": f"infini.{operator}@1:Sequence.IndexedOrSeparateState.out",
            "component": component, "cases": cases}


def causal_case(name, dtype, packed=False, indexed=False, invalid=False, empty=False, pitched=False):
    batches, tokens, channels, requests, pool = (1 if packed else 2), (0 if empty else 4 if packed else 2), 2, 2, 3
    reads, cu = [1, -1 if invalid else 0], [0, 2, tokens]
    if packed and tokens == 4 and not invalid:
        cu = [0, 1, 4]
    data = [cast((i + 1) * .25, dtype) for i in range(batches * tokens * channels)]
    weight = [cast(x, dtype) for x in (.25, -.5, .125, 1, -.25, .5, .25, -.5)]
    initial = [cast((slot + 1) * .125 + channel * .25 + j * .125, dtype)
               for slot in range(pool) for channel in range(channels) for j in range(3)]
    bias = [-.125, .25]
    output, final, updated = [-37.0] * len(data), [-37.0] * (requests * channels * 3), initial.copy()
    for b, read in enumerate(reads):
        if not 0 <= read < pool:
            continue
        begin, end = (cu[b], cu[b + 1]) if packed else (0, tokens)
        for channel in range(channels):
            history = initial[(read * channels + channel) * 3:(read * channels + channel + 1) * 3]
            offsets = [((0 if packed else b) * tokens + t) * channels + channel for t in range(begin, end)]
            history += [data[i] for i in offsets]
            for t, offset in enumerate(offsets):
                output[offset] = cast(bias[channel] + sum(weight[channel * 4 + j] * history[t + j] for j in range(4)), dtype)
            tail = history[-3:]
            final[(b * channels + channel) * 3:(b * channels + channel + 1) * 3] = tail
            if indexed:
                updated[(read * channels + channel) * 3:(read * channels + channel + 1) * 3] = tail
    return {"name": name,
        "input": tensor(data, [batches, tokens, channels], dtype, strides=[23, 7, 2] if pitched else None),
        "weight": tensor(weight, [channels, 1, 4], dtype, strides=[12, 8, 2] if pitched else None),
        "conv_state": tensor(initial, [pool, channels, 3], dtype, updated, [23, 9, 2] if pitched else None),
        "bias": tensor(bias, [channels], dtype),
        "cu_seqlens": tensor(cu, [3], "int32") if packed else None,
        "initial_state_indices": tensor(reads, [requests], "int64"),
        "final_state_indices": tensor(reads, [requests], "int32") if indexed else None,
        "out": tensor([-37.0] * len(data), [batches, tokens, channels], dtype, output, [27, 8, 3] if pitched else None),
        "final_conv_state": None if indexed else tensor([-37.0] * len(final), [requests, channels, 3], dtype, final),
        "attributes": {}}


def delta_case(name, chunk, dtype, gate_dtype, dim=64, packed=False, indexed=False,
               normalized=False, invalid=False, empty=False, empty_request=False):
    batches, tokens, heads, pool, requests = (1 if packed else 2), (0 if empty else 3 if chunk else 1), 2, 3, 2
    cu = [0, 0 if empty_request else 1, tokens]
    reads = [1, -1 if invalid else 0]
    q, k = [0.0] * (batches * tokens * dim), [0.0] * (batches * tokens * dim)
    v = [0.0] * (batches * tokens * heads * dim)
    gates, beta = [0.0] * (batches * tokens * heads), [.5, .25] * (batches * tokens)
    initial = [0.0] * (pool * heads * dim * dim)
    for row in range(batches * tokens):
        q[row * dim], q[row * dim + 1] = .5, -.25 if row % 2 else .25
        k[row * dim], k[row * dim + 2] = .5, .25
        for h in range(heads):
            v[(row * heads + h) * dim] = (row + 1) * (h + 1) * .25
            v[(row * heads + h) * dim + 1] = -(h + 1) * .125
    for slot in range(pool):
        for h in range(heads):
            base = (slot * heads + h) * dim * dim
            for dv in range(2):
                initial[base + dv * dim] = (slot + 1) * (h + 1) * .03125
                initial[base + dv * dim + 1] = -(dv + 1) * .015625
                initial[base + dv * dim + 2] = .0625
            if slot == 2:
                initial[base + dim * dim - 1] = .75
    output, final, updated = [-37.0] * len(v), [-37.0] * (requests * heads * dim * dim), initial.copy()
    for b, read in enumerate(reads):
        if not 0 <= read < pool:
            continue
        begin, end = (cu[b], cu[b + 1]) if packed else (0, tokens)
        for h in range(heads):
            state = initial[(read * heads + h) * dim * dim:(read * heads + h + 1) * dim * dim].copy()
            for t in range(begin, end):
                row = (0 if packed else b) * tokens + t
                qvec, kvec = q[row * dim:(row + 1) * dim], k[row * dim:(row + 1) * dim]
                qnorm = math.sqrt(sum(x * x for x in qvec) + 1e-6) if normalized else 1
                knorm = math.sqrt(sum(x * x for x in kvec) + 1e-6) if normalized else 1
                decay, strength = math.exp(gates[row * heads + h]), beta[row * heads + h]
                for dv in range(dim):
                    offset = dv * dim
                    projected = sum(state[offset + dk] * kvec[dk] / knorm for dk in range(dim))
                    delta = strength * (v[(row * heads + h) * dim + dv] - decay * projected)
                    for dk in range(dim):
                        state[offset + dk] = decay * state[offset + dk] + delta * kvec[dk] / knorm
                    output[(row * heads + h) * dim + dv] = cast(
                        sum(state[offset + dk] * qvec[dk] / qnorm for dk in range(dim)) / math.sqrt(dim), dtype)
            committed = [cast(x, dtype) for x in state]
            final[(b * heads + h) * dim * dim:(b * heads + h + 1) * dim * dim] = committed
            if indexed:
                updated[(read * heads + h) * dim * dim:(read * heads + h + 1) * dim * dim] = committed
    result = {"name": name, "q": tensor(q, [batches, tokens, 1, dim], dtype),
        "k": tensor(k, [batches, tokens, 1, dim], dtype), "v": tensor(v, [batches, tokens, heads, dim], dtype),
        "g": tensor(gates, [batches, tokens, heads], gate_dtype), "beta": tensor(beta, [batches, tokens, heads], gate_dtype),
        "initial_state": tensor(initial, [pool, heads, dim, dim], dtype, updated, atol=.002 if dtype != "float32" else 4e-5),
        "initial_state_indices": tensor(reads, [requests], "int64"),
        "final_state_indices": tensor(reads, [requests], "int32") if indexed else None,
        "out": tensor([-37.0] * len(v), [batches, tokens, heads, dim], dtype, output, atol=.002 if dtype != "float32" else 4e-5),
        "final_state": None if indexed else tensor([-37.0] * len(final), [requests, heads, dim, dim], dtype, final,
            atol=.002 if dtype != "float32" else 4e-5),
        "attributes": {"use_qk_l2norm": normalized, **({"chunk_size": 2} if chunk else {})}}
    if chunk:
        result["cu_seqlens"] = tensor(cu, [3], "int32") if packed else None
    return result


def generate(output):
    output.mkdir(parents=True, exist_ok=True)
    suites = {
        "causal_conv1d": suite("causal_conv1d", [
            causal_case("fp32_dense_pitched_separate", "float32", pitched=True),
            causal_case("fp16_packed_indexed", "float16", packed=True, indexed=True),
            causal_case("bf16_packed_invalid_slot_preserved", "bfloat16", packed=True, invalid=True),
            causal_case("fp32_zero_tokens_copy_history", "float32", empty=True)]),
        "chunk_gated_delta_rule": suite("chunk_gated_delta_rule", [
            delta_case("fp32_dense_indexed", True, "float32", "float32", indexed=True),
            delta_case("fp16_packed_normalized", True, "float16", "bfloat16", packed=True, normalized=True),
            delta_case("bf16_dim128_empty_packed_request", True, "bfloat16", "float32", dim=128, packed=True, empty_request=True),
            delta_case("fp32_zero_tokens_copy_state", True, "float32", "float32", empty=True)], workspace=True),
        "recurrent_gated_delta_rule": suite("recurrent_gated_delta_rule", [
            delta_case("fp32_indexed", False, "float32", "float32", indexed=True),
            delta_case("fp16_dim128_normalized", False, "float16", "float32", dim=128, normalized=True),
            delta_case("bf16_invalid_slot_preserved", False, "bfloat16", "float16", invalid=True, indexed=True)])}
    for name, data in suites.items():
        (output / (name + ".json")).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    generate(parser.parse_args().output)
