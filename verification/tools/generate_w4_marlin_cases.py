#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Independent checkpoint/layout and dense W4A16 goldens, no provider imports.

Public format permutation adapted from vLLM marlin_utils.py revision
ffc4f08c8ee130d4ea6347c1bf31ffd4f8af28ab, blob
f6d96f574d8a5f836e6618c2c2408d9fe81b125a. Same provenance as
tests/test_lm_native_w4.cc. Apache-2.0 attribution ships in the SDK.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import struct

K, N, M = 128, 64, 3
AWQ = [0, 4, 1, 5, 2, 6, 3, 7]
INTERLEAVE = [0, 2, 4, 6, 1, 3, 5, 7]


def cast(value, dtype):
    if dtype == "float16":
        return struct.unpack("e", struct.pack("e", value))[0]
    bits = struct.unpack("I", struct.pack("f", value))[0]
    bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
    return struct.unpack("f", struct.pack("I", bits))[0]


def compact(values):
    fill = Counter(values).most_common(1)[0][0] if values else 0
    return {"count": len(values), "fill": fill,
            "updates": [[i, x] for i, x in enumerate(values) if x != fill]}


def tensor(values, shape, dtype, expected=None, strides=None):
    result = {"values": compact(values), "shape": shape, "dtype": dtype}
    if dtype == "int32":
        result["storage"] = "integer"
    if expected is not None:
        result.update(expected=compact(expected), atol=.002 if dtype == "float16" else .02 if dtype == "bfloat16" else 0)
    if strides:
        result["strides"] = strides
    return result


def signed(word):
    return word if word < 1 << 31 else word - (1 << 32)


def pack(values, order):
    assert len(values) % 8 == 0
    return [signed(sum(values[i + j] << (4 * lane) for lane, j in enumerate(order)))
            for i in range(0, len(values), 8)]


def permute(values, order):
    assert len(values) % len(order) == 0 and sorted(order) == list(range(len(order)))
    return [values[start + i] for start in range(0, len(values), len(order)) for i in order]


def scale_order(single):
    return ([2 * i + j for i in range(4) for j in [0, 1, 8, 9, 16, 17, 24, 25]] if single
            else [i + 8 * j for i in range(8) for j in range(8)])


def weight_order():
    result = []
    for index in range(32):
        col = index // 4
        rows = [2 * (index % 4), 2 * (index % 4) + 1, 2 * (index % 4 + 4), 2 * (index % 4 + 4) + 1]
        block = [16 * row + col + 8 * half for half in range(2) for row in rows]
        result += [value + 256 * offset for offset in range(4) for value in block]
    assert sorted(result) == list(range(1024))
    return permute(result, INTERLEAVE)


def fixture(name, scheme, group, dtype, act=False, partial=False, bias=True, alpha=.75, padded=False):
    groups = 6 if partial else 1 if group == -1 else K // group
    original = ([0, 2, 3, 5][k % 4] if partial else k % groups if act else 0 if group == -1 else k // group
                for k in range(K))
    original = list(original)
    perm = sorted(range(K), key=lambda k: original[k]) if act else []
    g_idx = [original[k] for k in perm]
    q = [(k * 5 + n * 3 + (k // 16) * 7 + (n // 16) * 11) % 16 for k in range(K) for n in range(N)]
    zero = [4 + (g * 3 + n * 5) % 8 if scheme == 0 else 8 for g in range(groups) for n in range(N)]
    scales = [cast((1 + (g * 3 + n) % 7) / 64, dtype) for g in range(groups) for n in range(N)]
    activation = [cast(((m * 11 + k * 7) % 13 - 6) / 8, dtype) for m in range(M) for k in range(K)]
    biases = [cast((n % 9 - 4) / 32, dtype) for n in range(N)] if bias else []
    # Checkpoint lane positions: AWQ permutes N; GPTQ packs K.
    words = [0] * (K * N // 8)
    for k in range(K):
        for n in range(N):
            word = k * (N // 8) + n // 8 if scheme == 0 else (k // 8) * N + n
            lane = AWQ[n % 8] if scheme == 0 else k % 8
            words[word] |= q[k * N + n] << (4 * lane)
    checkpoint = [signed(x) for x in words]
    tiled = [q[(perm[kt * 16 + ik] if perm else kt * 16 + ik) * N + nt * 16 + j]
             for kt in range(K // 16) for nt in range(N // 16) for ik in range(16) for j in range(16)]
    packed = pack(permute(tiled, weight_order()), list(range(8)))
    prepared_scales = permute(scales, scale_order(group == -1 or group >= K))
    qzeros = pack(zero, [AWQ.index(lane) for lane in range(8)]) if scheme == 0 else []
    prepared_zeros = pack(permute(zero, scale_order(False)), INTERLEAVE) if scheme == 0 else []
    expected = []
    for m in range(M):
        for n in range(N):
            total = sum(activation[m * K + k] * (q[k * N + n] - zero[original[k] * N + n]) *
                        scales[original[k] * N + n] for k in range(K))
            expected.append(cast(cast(total, dtype) * alpha + (biases[n] if bias else 0), dtype))
    parameter_case = {"name": name, "attributes": {"scheme": scheme, "size_k": K, "group_size": group},
        "scales": tensor(scales, [groups, N], dtype),
        "scales_out": tensor([-11.] * len(scales), [groups, N], dtype, prepared_scales),
        "qzeros": tensor(qzeros, [groups, N // 8], "int32") if scheme == 0 else None,
        "zeros_out": tensor([-7] * len(qzeros), [groups, N // 8], "int32", prepared_zeros) if scheme == 0 else None}
    repack_case = {"name": name, "attributes": {"scheme": scheme},
        "qweight": tensor(checkpoint, [K, N // 8] if scheme == 0 else [K // 8, N], "int32"),
        "out": tensor([-7] * len(packed), [K // 16, 2 * N], "int32", packed),
        "perm": tensor(perm, [K], "int32") if act else None}
    strides = None
    if padded:
        physical = [-17.] * (M * (K + 8))
        for m in range(M):
            physical[m * (K + 8):m * (K + 8) + K] = activation[m * K:(m + 1) * K]
        activation = physical
        strides = [K + 8, 1]
    gemm_case = {"name": name, "attributes": {"scheme": scheme, "group_size": group, "is_k_full": not partial, "alpha": alpha},
        "a": tensor(activation, [M, K], dtype, strides=strides),
        "packed_weight": tensor(packed, [K // 16, 2 * N], "int32"),
        "scales": tensor(prepared_scales, [groups, N], dtype),
        "out": tensor([-11.] * (M * N), [M, N], dtype, expected),
        "zeros": tensor(prepared_zeros, [groups, N // 8], "int32") if scheme == 0 else None,
        "g_idx": tensor(g_idx, [K], "int32") if act else None,
        "perm": tensor(perm, [K], "int32") if act else None,
        "bias": tensor(biases, [N], dtype) if bias else None}
    return parameter_case, repack_case, gemm_case


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = [fixture("awq_f16_group32", 0, 32, "float16"),
             fixture("gptq_bf16_group64_act_full", 1, 64, "bfloat16", act=True),
             fixture("awq_bf16_channelwise_no_bias", 0, -1, "bfloat16", bias=False, alpha=1),
             fixture("gptq_f16_partial_global_scales_padded_a", 1, 32, "float16", act=True, partial=True, padded=True),
             fixture("gptq_f16_group128_single", 1, 128, "float16", alpha=-.5),
             fixture("awq_bf16_group64", 0, 64, "bfloat16", alpha=1.25)]
    names = [("w4_marlin_parameters", "Checkpoint.MarlinV1.out"), ("w4_marlin_repack", "Checkpoint.MarlinV1.out"),
             ("w4_marlin_gemm", "MarlinV1.OptionalOperands.out")]
    args.output.mkdir(parents=True, exist_ok=True)
    for i, (name, overload) in enumerate(names):
        component = {"header": "infini/ops/testing/tensor_cases.h", "fixture": "testing::TensorCases",
                     "runner": "testing::run_nvidia_tensor_cases", "device": "nvidia", "format": "tensor_cases"}
        if i == 2:
            component["context_setup"] = "testing::provide_nvidia_test_workspace"
        suite = {"contract": "infini." + name + "@1:" + overload, "component": component, "cases": [case[i] for case in cases]}
        (args.output / (name + ".json")).write_text(json.dumps(suite, indent=2) + "\n")


if __name__ == "__main__":
    main()
