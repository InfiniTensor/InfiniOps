"""Run and verify the eager legacy Embedding pair on an admitted Hygon card."""

import hashlib
import math
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conformance.hygon_eager_pair import collect_pair, run_cli
from conformance.sources import sha256_file
from tools.verify_hygon_mixed_graph_pair import check_loader, require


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


def check_results(directory, gpu, bdf, arms, stack, openmp, runtime):
    libraries, outputs = {}, {}
    for role, (_, _, ops, ops_hash) in arms.items():
        out = directory / role
        require((out / "exit").read_text().strip() == "0", f"{role}: unsuccessful execution")
        require((out / "stdout").read_text().splitlines() == [
            f"HYGON_EMBEDDING_EAGER_COMPLETE ordinal={gpu} pci={bdf}"], f"{role}: incomplete run or wrong PCI device")
        loaded, trace_hash, vendor = check_loader(out, ops, ops_hash, stack, openmp, runtime)
        libraries[role] = {"loaded": loaded, "vendor": vendor, "loader_sha256": trace_hash}
        outputs[role] = check_payloads(out / "data")
    require(outputs["old"] == outputs["new"], "Embedding output or in-place storage differs between arms")
    return libraries, {name: hashlib.sha256(raw).hexdigest() for name, raw in outputs["old"].items()}


def run_pair(args):
    collect_pair(args, check_results, report_name="embedding-pair.json",
                 status="HYGON_EAGER_EMBEDDING_PAIR_MATCHED")


if __name__ == "__main__":
    run_cli(__doc__, run_pair)
