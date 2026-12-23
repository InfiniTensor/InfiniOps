"""Verify physical output storage against reference values and across two SDKs."""
import math
from pathlib import Path
import struct
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def references():
    yield "scalar.bin", [8, -99, 6, -99], set()
    yield "padding.bin", [8, 6, -99, 3, 4, -99, 8, 6, -99], set()
    for case, table, ids, limit, p in (
        ("l2", [3, 4, -91, 5, 12, -92, 8, 6, -93], [2, 0, 2], 5, 2),
        ("l1", [-3, 4, -91, 5, -12, -92, -15, 8, -93], [1, 1, 0], 3, 1),
    ):
        changed = set()
        for row in set(ids):
            start = row * 3
            coords = table[start:start + 2]
            norm = math.hypot(*coords) if p == 2 else sum(map(abs, coords))
            if norm > limit:
                for i in (start, start + 1):
                    table[i] *= limit / (norm + 1e-7)
                    changed.add(i)
        yield f"{case}-table.bin", table, changed
        output, approximate = [], set()
        for row in ids:
            for col in (0, 1):
                offset = row * 3 + col
                if offset in changed:
                    approximate.add(len(output))
                output.append(table[offset])
            output.append(-99)
        yield f"{case}-out.bin", output, approximate


def check_payloads(directory):
    payloads = {}
    for name, expected, approximate in references():
        raw = (directory / name).read_bytes()
        require(len(raw) == 4 * len(expected), f"{name}: incorrect FP32 storage length")
        values = struct.unpack(f"<{len(expected)}f", raw)
        for i, (actual, ref) in enumerate(zip(values, expected)):
            ok = (math.isclose(actual, ref, rel_tol=2e-6, abs_tol=2e-6) if i in approximate
                  else actual == ref)
            require(ok, f"{name}[{i}]: got {actual}, expected {ref}")
        payloads[name] = raw
    return payloads


def compare(old, new):
    require(check_payloads(old) == check_payloads(new),
            "Embedding output or in-place storage differs between arms")


if __name__ == "__main__":
    old, new = sys.argv[1:]
    compare(Path(old), Path(new))
