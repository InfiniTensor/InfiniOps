#!/usr/bin/env python3
"""Run the installed-SDK mixed Graph pair on one admitted Hygon device."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conformance.runtime_libraries import read_runtime_lock, verify_runtime_paths
from conformance.sources import sha256_file, write_json_new
from tools import run_hygon_lm_smoke as admission
from tools import verify_hygon_mixed_graph_pair as pair


def run_pair(args):
    arms = {
        "old": (args.old_consumer, args.old_consumer_sha256, args.old_ops, args.old_ops_sha256),
        "new": (args.new_consumer, args.new_consumer_sha256, args.new_ops, args.new_ops_sha256),
    }
    pair.require(args.old_consumer != args.new_consumer and args.old_ops.resolve() != args.new_ops.resolve()
                 and args.old_consumer_sha256 != args.new_consumer_sha256
                 and args.old_ops_sha256 != args.new_ops_sha256,
                 "Expected independent old and candidate Graph consumers and Ops artifacts")
    consumer_digests, rt_paths = {}, {}
    stack_data = args.stack_lock.read_bytes()
    stack, stack_hash = pair.load_hygon_stack_lock(args.stack_lock)
    library_dirs = [args.dtk_cuda_root / "lib64", *args.runtime_library_dir]
    for family, soname in pair.SHARED.items():
        if family == "libinfinirt.so":
            continue
        path = (args.dtk_cuda_root / "lib64" / soname).resolve(strict=True)
        pair.require(sha256_file(path) == stack[soname], f"Target DTK differs from lock: {soname}")
    for arm, (consumer, consumer_digest, ops, digest) in arms.items():
        pair.require(sha256_file(consumer) == consumer_digest,
                     f"{arm}: Graph consumer differs from the frozen build")
        pair.require(sha256_file(ops.resolve(strict=True)) == digest,
                     f"{arm}: Ops differs from the frozen SDK")
        rt_paths[arm] = pair.verify_infini_rt([ops.parent, *library_dirs], stack["libinfinirt.so"])
        consumer_digests[arm] = consumer_digest

    runtime_lock_data = args.runtime_lock.read_bytes() if args.runtime_lock else None
    if runtime_lock_data is not None:
        lock = read_runtime_lock(runtime_lock_data)
        paths = {str(Path(entry["path"]).resolve(strict=True)) for entry in lock.values()}
        verify_runtime_paths(paths, lock)
    env = dict(os.environ, LD_BIND_NOW="1", LD_LIBRARY_PATH=os.pathsep.join(map(str, library_dirs)))
    for name in ("LD_PRELOAD", "LD_AUDIT", "LD_DEBUG", "LD_DEBUG_OUTPUT"):
        env.pop(name, None)

    args.output.mkdir()
    stack_snapshot = args.output / "hygon-stack.lock.json"
    stack_snapshot.write_bytes(stack_data)
    _, snapshot_hash = pair.load_hygon_stack_lock(stack_snapshot)
    pair.require(snapshot_hash == stack_hash, "Stack lock changed while reading preflight inputs")
    if runtime_lock_data is not None:
        (args.output / "vendor-runtime.lock.json").write_bytes(runtime_lock_data)
    preflight_path = args.output / "preflight.json"
    write_json_new(preflight_path, {
        "status": "HYGON_MIXED_GRAPH_INPUTS_CHECKED",
        "stack_lock_sha256": stack_hash,
        "dtk_openmp_sha256": args.dtk_openmp_sha256,
        "fused_rms_rebind": args.fused_rms_rebind,
        "arms": {arm: {"consumer": str(consumer), "consumer_sha256": consumer_digests[arm],
                       "ops": str(ops), "ops_sha256": digest, "infini_rt": str(rt_paths[arm])}
                 for arm, (consumer, _, ops, digest) in arms.items()},
    })
    preflight_hash = sha256_file(preflight_path)
    with admission.card_lock(args.lock_dir, args.pci_bdf):
        bus_map = admission.query_smi(args, "smi-bus-map", ["--showbus"], env)
        card = admission.find_smi_card(bus_map, args.pci_bdf)
        for arm, (consumer, consumer_digest, ops, _) in arms.items():
            admission.snapshot(args, f"{arm}-before-1", card, env)
            time.sleep(3)
            admission.snapshot(args, f"{arm}-before-2", card, env)
            out = args.output / f"graph-{arm}"
            out.mkdir()
            worker_env = dict(env, LD_DEBUG="libs", LD_DEBUG_OUTPUT=str(out / "loader"),
                              LD_LIBRARY_PATH=os.pathsep.join(map(str, [ops.parent, *library_dirs])))
            command = [str(consumer), str(args.gpu), args.pci_bdf, str(out)]
            if args.fused_rms_rebind:
                command.append("--fused-rms-rebind")
            with (out / "run.log").open("xb") as stdout, (out / "stderr.log").open("xb") as stderr:
                result = subprocess.run(command, cwd=args.output, env=worker_env,
                                        stdout=stdout, stderr=stderr, timeout=180)
            (out / "exit").write_text(f"{result.returncode}\n", encoding="utf-8")
            time.sleep(3)
            admission.snapshot(args, f"{arm}-after", card, env)
            pair.require(result.returncode == 0, f"{arm}: Graph process exited {result.returncode}")
            pair.require(sha256_file(consumer) == consumer_digest,
                         f"{arm}: Graph consumer changed during the run")

        report = pair.compare(args.output, gpu=args.gpu, bdf=args.pci_bdf,
                              old_ops=args.old_ops, new_ops=args.new_ops,
                              old_digest=args.old_ops_sha256, new_digest=args.new_ops_sha256,
                              openmp_digest=args.dtk_openmp_sha256,
                              runtime_lock_data=runtime_lock_data,
                              fused_rms_rebind=args.fused_rms_rebind)
        pair.require(report["stack_lock_sha256"] == stack_hash, "Stack lock changed during the run")
        pair.require(report["preflight_sha256"] == preflight_hash and report["infini_rt_path_verified"],
                     "Preflight changed during the run")
        report["smi_card"] = card
        report["consumer_sha256"] = consumer_digests
        report["smi_evidence_sha256"] = {
            name: sha256_file(args.output / f"{name}.json")
            for name in ("smi-bus-map", *(f"{arm}-{phase}" for arm in arms
                                          for phase in ("before-1", "before-2", "after")))
        }
        write_json_new(args.output / "hygon-mixed-graph-pair.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arm in ("old", "new"):
        parser.add_argument(f"--{arm}-consumer", type=Path, required=True)
        parser.add_argument(f"--{arm}-consumer-sha256", required=True)
        parser.add_argument(f"--{arm}-ops", type=Path, required=True)
        parser.add_argument(f"--{arm}-ops-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for both runs")
    parser.add_argument("--stack-lock", type=Path, required=True)
    parser.add_argument("--runtime-lock", type=Path, help="Frozen additional vendor DSO paths and SHA-256 values")
    parser.add_argument("--dtk-openmp-sha256")
    parser.add_argument("--fused-rms-rebind", action="store_true")
    parser.add_argument("--gpu", type=int, required=True, help="DTK device ordinal")
    parser.add_argument("--pci-bdf", type=str.lower, required=True)
    parser.add_argument("--idle-vram-mib", type=int, required=True)
    parser.add_argument("--dtk-cuda-root", type=Path, required=True)
    parser.add_argument("--runtime-library-dir", type=Path, action="append", default=[])
    parser.add_argument("--hy-smi", default="hy-smi")
    parser.add_argument("--lock-dir", type=Path, default=Path("/tmp"))
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Hygon device Graph requires Linux")
    if args.gpu < 0 or args.idle_vram_mib < 0 or not pair.FULL_PCI_BDF.fullmatch(args.pci_bdf):
        parser.error("Expected nonnegative device and idle VRAM values and a full PCI address")
    digests = [args.old_ops_sha256, args.new_ops_sha256,
               args.old_consumer_sha256, args.new_consumer_sha256]
    if args.dtk_openmp_sha256 is not None:
        digests.append(args.dtk_openmp_sha256)
    if not all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in digests):
        parser.error("Expected lowercase SHA-256 values")
    args.output = Path(os.path.abspath(args.output))
    try:
        for name in ("old_consumer", "new_consumer", "old_ops", "new_ops"):
            setattr(args, name, Path(os.path.abspath(getattr(args, name))))
        args.old_consumer = args.old_consumer.resolve(strict=True)
        args.new_consumer = args.new_consumer.resolve(strict=True)
        for directory in (args.dtk_cuda_root, args.lock_dir, *args.runtime_library_dir):
            pair.require(directory.is_absolute() and directory.is_dir(),
                         f"Expected an existing absolute DTK, runtime or lock directory: {directory}")
        print(json.dumps(run_pair(args)))
    except (KeyError, ValueError, OSError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"Hygon mixed Graph failed: {error}\n")


if __name__ == "__main__":
    main()
