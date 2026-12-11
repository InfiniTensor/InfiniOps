"""Compare installed Hygon GEMM interfaces against the fixed legacy SDK."""

import hashlib
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conformance.hygon_eager_pair import collect_pair, run_cli
from tools.verify_hygon_mixed_graph_pair import check_loader, require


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


def check_results(directory, gpu, bdf, arms, stack, openmp, runtime):
    libraries, outputs = {}, {}
    for role, (_, _, ops, ops_hash) in arms.items():
        out = directory / role
        require((out / "exit").read_text().strip() == "0", f"{role}: unsuccessful execution")
        require((out / "stdout").read_text().splitlines() == [
            f"HYGON_GEMM_EAGER_COMPLETE ordinal={gpu} pci={bdf}"], f"{role}: incomplete run or wrong PCI device")
        loaded, trace_hash, vendor = check_loader(out, ops, ops_hash, stack, openmp, runtime)
        libraries[role] = {"loaded": loaded, "vendor": vendor, "loader_sha256": trace_hash}
        names = set(LEGACY_CASES)
        if role == "new":
            names.update(MODERN_CASES)
        outputs[role] = {name: (out / "data" / name).read_bytes() for name in sorted(names)}
    compare_payloads(outputs["old"], outputs["new"])
    return libraries, {name: hashlib.sha256(raw).hexdigest() for name, raw in outputs["new"].items()}


def run_pair(args):
    collect_pair(args, check_results, report_name="gemm-pair.json", status="HYGON_EAGER_GEMM_PAIR_MATCHED")


if __name__ == "__main__":
    run_cli(__doc__, run_pair)
