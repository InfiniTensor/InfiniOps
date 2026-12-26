"""Write storage-word fixtures to stdout using only Python's standard library."""
import json
import math
from pathlib import Path
import random
import struct
import sys


def encode(value, dtype):
    if dtype == "float64":
        return int.from_bytes(struct.pack("<d", value), "little")
    if dtype == "fp16":
        return int.from_bytes(struct.pack("<e", value), "little")
    bits = int.from_bytes(struct.pack("<f", value), "little")
    if dtype == "bf16":
        return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return bits


def decode(bits, dtype):
    if dtype == "fp16":
        return struct.unpack("<e", bits.to_bytes(2, "little"))[0]
    if dtype == "bf16":
        bits <<= 16
    return struct.unpack("<f", bits.to_bytes(4, "little"))[0]


def tensor(view, dtype):
    shape = view["shape"]
    strides = view.get("strides", [math.prod(shape[i+1:]) for i in range(len(shape))])
    values = view["values"]
    print(len(shape), len(values), *shape, *strides, *(encode(x, dtype) for x in values))


def main():
    suite = json.loads(Path(sys.argv[1]).read_text())
    assert suite["contract"] == "infini.silu_and_mul@1:PackedTensor.out"
    cases = suite["cases"] + suite["shared_cases"] + suite["session_cases"]
    print(len(cases))
    for case in cases:
        dtype = case["input"].get("dtype", "float32")
        reject = "expect_reject" in case or dtype == "float64" or "strides" in case["input"]
        print(case["name"], dtype, int(reject))
        tensor(case["input"], dtype)
        tensor(case["out"], dtype)
        if not reject:
            print(*(encode(x, dtype) for x in case["out"]["expected"]))
    for dtype in ("bf16", "fp16", "fp32"):
        rng = random.Random(241)
        pairs = [(1., 1.109375), (-1., 3.), (0., -2.), (2., -1.5)]
        pairs += [(rng.uniform(-8, 8), rng.uniform(-4, 4)) for _ in range(8192)]
        print(len(pairs))
        for x, y in pairs:
            gate, value = encode(x, dtype), encode(y, dtype)
            g, v = decode(gate, dtype), decode(value, dtype)
            silu = g / (1 + math.exp(-g))
            print(gate, value, encode(silu * v, dtype),
                  encode(decode(encode(silu, dtype), dtype) * v, dtype))


if __name__ == "__main__":
    main()
