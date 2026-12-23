"""Verify physical output storage against reference values and across two SDKs."""
from pathlib import Path
import struct
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


LEGACY_CASES = {"legacy-call.bin": 1, "legacy-prepared.bin": 2, "legacy-rebound.bin": 0.5}
MODERN_CASES = {"modern-default.bin", "modern-full.bin"}


def reference(alpha, *, full_precision):
    # 64 equal summands. The low bits survive FP32 but disappear when rounding the operands to TF32.
    delta = 2**-6 if full_precision else 0
    values = []
    for value in ((64 + delta) * alpha, (-128 - 2 * delta) * alpha):
        values.extend(([value] * 64 + [-99] * 8) * 64)
        values.extend([-99] * 8)
    return struct.pack(f"<{len(values)}f", *values)


def compare_payloads(old, candidate):
    for name, alpha in LEGACY_CASES.items():
        observed = old[name]
        require(observed == candidate[name], f"{name}: legacy output differs between the SDKs")
        require(observed in (reference(alpha, full_precision=True), reference(alpha, full_precision=False)),
                f"{name}: legacy arithmetic, alpha or guard storage differs from the reference")
    require(candidate["modern-default.bin"] == old["legacy-call.bin"],
            "typed default changed the frozen GEMM recipe")
    require(candidate["modern-full.bin"] == reference(1, full_precision=True),
            "typed FullFp32 lost a representable low bit or modified guard storage")


def compare(old, new):
    def load(path, names):
        return {name: (path / name).read_bytes() for name in names}
    compare_payloads(load(old, LEGACY_CASES), load(new, MODERN_CASES.union(LEGACY_CASES)))


if __name__ == "__main__":
    old, new = sys.argv[1:]
    compare(Path(old), Path(new))
