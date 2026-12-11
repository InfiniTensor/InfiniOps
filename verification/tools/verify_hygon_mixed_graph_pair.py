#!/usr/bin/env python3
"""Verify sealed replay outputs, loaded SDKs and DTK libraries for the mixed Graph."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conformance.runtime_libraries import read_runtime_lock, verify_runtime_paths
from conformance.sources import sha256_file, write_json_new
from tools.probe_metax_lm_checkpoint import FULL_PCI_BDF, load_hygon_stack_lock


DEVICE = re.compile(r"DEVICE ordinal=(\d+) pci=(\S+)", re.IGNORECASE)
TOPOLOGY = re.compile(r"GRAPH nodes=(\d+) edges=(\d+)")
COMPLETE = "PASS mixed Graph replays=2 legacy_capture_safe=false"
FUSED_RMS_COMPLETE = "PASS legacy fused RMS prepared epsilon and live bindings"
LOAD = re.compile(r"^[ \t]*(\d+):[ \t]+calling init:[ \t]+(.+)$", re.MULTILINE)
SHARED = {
    "libinfinirt.so": "libinfinirt.so",
    "libcudart.so": "libcudart.so.12",
    "libcublas.so": "libcublas.so.12",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_infini_rt(library_dirs, pinned_digest):
    # Resolve the first InfiniRT in the search order supplied to the child.
    paths = (folder / "libinfinirt.so" for folder in library_dirs)
    runtime = next((path for path in paths if path.is_file()), None)
    require(runtime is not None and sha256_file(runtime) == pinned_digest, "Wrong InfiniRT")
    return runtime.resolve(strict=True)


def check_loader(directory, expected_ops_path, expected_ops_hash, stack, openmp_digest,
                 runtime_lock):
    logs = list(directory.glob("loader.*"))
    require(len(logs) == 1 and logs[0].suffix[1:].isdecimal(),
            f"{directory.name}: expected one loader trace")
    trace = logs[0]
    raw = trace.read_text(encoding="utf-8")
    paths = {Path(path.strip()) for pid, path in LOAD.findall(raw)
             if pid == trace.suffix[1:] and Path(path.strip()).is_absolute()}
    mapping = {}
    pinned_libraries = {family: stack[soname] for family, soname in SHARED.items()}
    if openmp_digest is not None:
        pinned_libraries["libomp.so"] = openmp_digest
    elif any(path.name == "libomp.so" or path.name.startswith("libomp.so.") for path in paths):
        raise ValueError(f"{directory.name}: loaded OpenMP requires a fixed DTK hash")
    for family in ("libinfiniops.so", *pinned_libraries):
        candidates = {path.resolve(strict=True) for path in paths
                      if path.name == family or path.name.startswith(family + ".")}
        require(len(candidates) == 1, f"{directory.name}: expected exactly one {family}")
        loaded = next(iter(candidates))
        digest = sha256_file(loaded)
        if family == "libinfiniops.so":
            require(loaded == expected_ops_path.resolve(strict=True) and digest == expected_ops_hash,
                    f"{directory.name}: loaded Ops differs from the frozen SDK")
        else:
            require(digest == pinned_libraries[family], f"{directory.name}: unlocked {family}")
        mapping[family] = {"path": str(loaded), "sha256": digest}
    locked_paths = {str(path.resolve(strict=True)) for path in paths
                    if any(path.name == family or path.name.startswith(family + ".")
                           for family in runtime_lock)}
    return mapping, sha256_file(trace), verify_runtime_paths(locked_paths, runtime_lock)


def expected_replays():
    # Same fixed inputs as the C++ fixture; recompute every stage independently.
    rhs = (5, 6, 7, 8)
    bias = (0.25, -0.5, 0.25, -0.5)
    for replay, source in enumerate(((1, 2, 3, 4), (2, -1, -3, 1))):
        gemm = tuple(sum(source[row * 2 + k] * rhs[k * 2 + col] for k in range(2))
                     for row in range(2) for col in range(2))
        norm = [math.sqrt((gemm[row * 2] ** 2 + gemm[row * 2 + 1] ** 2) / 2 + 0.25)
                for row in range(2)]
        rms = tuple(gemm[i] * (1.0, 0.5)[i % 2] / norm[i // 2] for i in range(4))
        add = tuple(value + bias[i] for i, value in enumerate(rms))
        for stage, values in (("gemm", gemm), ("rms", rms), ("add", add)):
            yield f"{stage}-{replay}.bin", values


def expected_fused_rms_rebind():
    cases = (
        ((1, -2, 91, 2, 0, 92), (2, 1, 81, 82, -1, 3, 83, 84), (2, 3)),
        ((-3, 0, 71, 0, -1, 72), (2, 3, 61, 62, 3, 0, 63, 64), (1, 1)),
    )
    guards = {2, 5}
    for index, (x, residual, weight) in enumerate(cases):
        normalized, summed = list(x), list(residual)
        for row in range(2):
            values = [x[row * 3 + col] + residual[row * 4 + col] for col in range(2)]
            inverse_rms = 1 / math.sqrt(sum(value * value for value in values) / 2 + 4)
            for col, value in enumerate(values):
                summed[row * 4 + col] = value
                normalized[row * 3 + col] = value * inverse_rms * weight[col]
        yield f"fused-input-{index}.bin", normalized, guards
        yield f"fused-residual-{index}.bin", summed, set(range(len(summed)))


def check_arm(directory, expected_ops_path, expected_ops_hash, stack, gpu, bdf, openmp_digest,
              runtime_lock, fused_rms_rebind):
    require((directory / "exit").read_text(encoding="utf-8").strip() == "0",
            f"{directory.name}: Graph process did not exit successfully")
    logfile = directory / "run.log"
    lines = logfile.read_text(encoding="utf-8").splitlines()
    expected_tail = [COMPLETE, FUSED_RMS_COMPLETE] if fused_rms_rebind else [COMPLETE]
    require(lines[2:] == expected_tail, f"{directory.name}: incomplete Graph or fused RMS trace")
    device = DEVICE.fullmatch(lines[0])
    topology = TOPOLOGY.fullmatch(lines[1])
    require(device and int(device[1]) == gpu and device[2].lower() == bdf,
            f"{directory.name}: wrong physical DCU")
    require(topology and int(topology[1]) >= 3 and int(topology[2]) >= 2,
            f"{directory.name}: Graph has insufficient nodes or dependencies")
    libraries, trace_sha256, vendor_libraries = check_loader(
        directory, expected_ops_path, expected_ops_hash, stack, openmp_digest, runtime_lock)

    payloads = {}
    for name, expected in expected_replays():
        raw = (directory / name).read_bytes()
        require(len(raw) == 16, f"{directory.name}/{name}: expected four FP32 values")
        values = struct.unpack("<4f", raw)
        correct = (values == expected if name.startswith("gemm-") else
                   all(math.isclose(value, reference, rel_tol=2e-5, abs_tol=2e-6)
                       for value, reference in zip(values, expected)))
        require(correct,
                f"{directory.name}/{name}: differs from independent reference")
        payloads[name] = raw
    if fused_rms_rebind:
        for name, expected, exact in expected_fused_rms_rebind():
            raw = (directory / name).read_bytes()
            require(len(raw) == 4 * len(expected), f"{directory.name}/{name}: wrong FP32 payload size")
            actual = struct.unpack(f"<{len(expected)}f", raw)
            require(all((value == reference if i in exact else
                         math.isclose(value, reference, rel_tol=2e-5, abs_tol=2e-6))
                        for i, (value, reference) in enumerate(zip(actual, expected))),
                    f"{directory.name}/{name}: differs from independent fused RMS reference")
            payloads[name] = raw
    return ({
        "graph": {"nodes": int(topology[1]), "edges": int(topology[2])},
        "libraries": libraries,
        "vendor_libraries": vendor_libraries,
        "run_log_sha256": sha256_file(logfile),
        "loader_trace_sha256": trace_sha256,
    }, payloads)


def compare(directory, *, gpu, bdf, old_ops, new_ops, old_digest, new_digest, openmp_digest=None,
            runtime_lock_data=None, fused_rms_rebind=False):
    require(gpu >= 0 and FULL_PCI_BDF.fullmatch(bdf), "Expected ordinal and full PCI BDF")
    require(old_ops.resolve() != new_ops.resolve() and old_digest != new_digest,
            "Expected independent old and candidate Ops artifacts")
    require(openmp_digest is None or re.fullmatch(r"[0-9a-f]{64}", openmp_digest),
            "Expected a lowercase DTK OpenMP SHA-256")
    stack, stack_hash = load_hygon_stack_lock(directory / "hygon-stack.lock.json")
    runtime_lock = read_runtime_lock(runtime_lock_data) if runtime_lock_data is not None else {}
    old, expected = check_arm(directory / "graph-old", old_ops, old_digest, stack, gpu,
                              bdf.lower(), openmp_digest, runtime_lock, fused_rms_rebind)
    new, actual = check_arm(directory / "graph-new", new_ops, new_digest, stack, gpu,
                            bdf.lower(), openmp_digest, runtime_lock, fused_rms_rebind)
    preflight_path = directory / "preflight.json"
    preflight_data = preflight_path.read_bytes() if preflight_path.is_file() else None
    rt_paths = {}
    if preflight_data is not None:
        preflight = json.loads(preflight_data)
        require(preflight["stack_lock_sha256"] == stack_hash, "Preflight stack lock differs from the saved lock")
        arms = preflight["arms"]
        rt_paths = {arm: arms[arm]["infini_rt"] for arm in ("old", "new") if "infini_rt" in arms[arm]}
    if rt_paths:
        require(len(rt_paths) == 2, "Expected preflight InfiniRT paths for both arms")
        for arm, observed in (("old", old), ("new", new)):
            require(observed["libraries"]["libinfinirt.so"]["path"] == rt_paths[arm],
                    f"{arm}: loaded InfiniRT differs from the preflight path")
    require(new["graph"] == old["graph"],
            f"Candidate changed captured Graph counts: old={old['graph']}, candidate={new['graph']}")
    require(all(actual[name] == data for name, data in expected.items() if not name.startswith("fused-")),
            "Candidate changed device Graph replay bytes")
    require(actual == expected, "Candidate changed legacy fused RMS output bytes")
    return {
        "status": "HYGON_EXPLICIT_MIXED_GRAPH_PAIR_MATCHED",
        "scope": "Legacy slot 0 GEMM, RMSNorm and Add in one DTK stream, two FP32 replays",
        "device": {"ordinal": gpu, "pci_bdf": bdf.lower()},
        "stack_lock_sha256": stack_hash,
        "preflight_sha256": hashlib.sha256(preflight_data).hexdigest() if preflight_data is not None else None,
        "infini_rt_path_verified": bool(rt_paths),
        "vendor_runtime_lock_sha256": (hashlib.sha256(runtime_lock_data).hexdigest()
                                       if runtime_lock_data is not None else None),
        "old": old,
        "candidate": new,
        "replay_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in actual.items()
                          if not name.startswith("fused-")},
        "legacy_fused_rms_rebind_verified": fused_rms_rebind,
        "legacy_fused_rms_rebind_sha256": {
            name: hashlib.sha256(data).hexdigest() for name, data in actual.items() if name.startswith("fused-")
        },
        "infinilm_graph_qualified": False,
        "performance_qualified": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--pci-bdf", required=True)
    parser.add_argument("--old-ops", type=Path, required=True)
    parser.add_argument("--new-ops", type=Path, required=True)
    parser.add_argument("--old-ops-sha256", required=True)
    parser.add_argument("--new-ops-sha256", required=True)
    parser.add_argument("--dtk-openmp-sha256", help="Required when the Graph host loads DTK libomp")
    parser.add_argument("--runtime-lock", type=Path, help="Frozen vendor DSO paths and SHA-256 values")
    parser.add_argument("--fused-rms-rebind", action="store_true")
    args = parser.parse_args()
    try:
        result = compare(args.run_dir, gpu=args.gpu, bdf=args.pci_bdf,
                         old_ops=args.old_ops, new_ops=args.new_ops,
                         old_digest=args.old_ops_sha256, new_digest=args.new_ops_sha256,
                         openmp_digest=args.dtk_openmp_sha256,
                         runtime_lock_data=args.runtime_lock.read_bytes() if args.runtime_lock else None,
                         fused_rms_rebind=args.fused_rms_rebind)
        write_json_new(args.run_dir / "hygon-mixed-graph-pair.json", result)
    except (KeyError, ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
