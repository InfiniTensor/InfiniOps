"""Admission and artifact checks shared by Hygon eager SDK pair fixtures."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from conformance.runtime_libraries import read_runtime_lock
from conformance.sources import sha256_file, write_json_new
from tools import run_hygon_lm_smoke as admission
from tools.verify_hygon_mixed_graph_pair import FULL_PCI_BDF, load_hygon_stack_lock, require, verify_infini_rt


def collect_pair(args, check_results, *, report_name, status):
    require(args.gpu >= 0 and args.idle_vram_mib >= 0 and FULL_PCI_BDF.fullmatch(args.pci_bdf),
            "Expected nonnegative device and idle VRAM values and a full PCI address")
    manifest = json.loads(args.artifacts.read_bytes())
    arms = {}
    for role in ("old", "new"):
        arm = manifest[role]
        consumer, ops = Path(arm["consumer"]), Path(arm["ops"])
        require(consumer.is_absolute() and ops.is_absolute(), f"{role}: expected absolute artifact paths")
        consumer = consumer.resolve(strict=True)
        require(sha256_file(consumer) == arm["consumer_sha256"] and sha256_file(ops) == arm["ops_sha256"],
                f"{role}: frozen consumer or SDK hash mismatch")
        arms[role] = (consumer, arm["consumer_sha256"], ops, arm["ops_sha256"])
    require(arms["old"][0] != arms["new"][0], "Expected separately built old and candidate consumers")
    require(arms["old"][2].resolve() != arms["new"][2].resolve() and arms["old"][3] != arms["new"][3],
            "Expected distinct old and candidate Ops artifacts")
    stack, stack_hash = load_hygon_stack_lock(args.stack_lock)
    dtk_libs = args.dtk_cuda_root.resolve(strict=True) / "lib64"
    for lib in ("libcudart.so.12", "libcublas.so.12"):
        require(sha256_file(dtk_libs / lib) == stack[lib], f"Wrong DTK {lib}")
    runtime_data = args.runtime_lock.read_bytes() if args.runtime_lock else None
    runtime = read_runtime_lock(runtime_data) if runtime_data is not None else {}
    libs = [dtk_libs, *(p.resolve(strict=True) for p in args.runtime_library_dir)]
    rt_paths = {role: verify_infini_rt([ops.parent, *libs], stack["libinfinirt.so"])
                for role, (_, _, ops, _) in arms.items()}
    env = dict(os.environ, LD_BIND_NOW="1", LD_LIBRARY_PATH=os.pathsep.join(map(str, libs)))
    for key in ("LD_PRELOAD", "LD_AUDIT", "LD_DEBUG", "LD_DEBUG_OUTPUT"):
        env.pop(key, None)
    args.output = args.output.absolute()
    args.output.mkdir()
    with admission.card_lock(args.lock_dir, args.pci_bdf):
        bus = admission.query_smi(args, "smi-bus-map", ["--showbus"], env)
        card = admission.find_smi_card(bus, args.pci_bdf)
        for role, (consumer, consumer_hash, ops, _) in arms.items():
            admission.snapshot(args, f"{role}-before-1", card, env)
            time.sleep(3)
            admission.snapshot(args, f"{role}-before-2", card, env)
            out = args.output / role
            out.mkdir()
            run_env = dict(env, LD_DEBUG="libs", LD_DEBUG_OUTPUT=str(out / "loader"),
                           LD_LIBRARY_PATH=os.pathsep.join(map(str, [ops.parent, *libs])))
            with (out / "stdout").open("xb") as stdout, (out / "stderr").open("xb") as stderr:
                run = subprocess.run([str(consumer), str(args.gpu), args.pci_bdf, str(out / "data")],
                                     env=run_env, cwd=out, stdout=stdout, stderr=stderr, timeout=120)
            (out / "exit").write_text(f"{run.returncode}\n")
            time.sleep(3)
            admission.snapshot(args, f"{role}-after", card, env)
            require(run.returncode == 0 and sha256_file(consumer) == consumer_hash, f"{role}: fixture failed")
        loaded, payloads = check_results(args.output, args.gpu, args.pci_bdf, arms, stack,
                                         args.dtk_openmp_sha256, runtime)
        for role, rt in rt_paths.items():
            require(loaded[role]["loaded"]["libinfinirt.so"]["path"] == str(rt),
                    f"{role}: loaded InfiniRT differs from the preflight path")
        write_json_new(args.output / report_name, {
            "status": status, "gpu": args.gpu, "pci_bdf": args.pci_bdf,
            "smi_card": card, "artifacts": manifest, "libraries": loaded, "stack_lock_sha256": stack_hash,
            "runtime_lock_sha256": hashlib.sha256(runtime_data).hexdigest() if runtime_data is not None else None,
            "payload_sha256": payloads,
        })


def run_cli(description, run_pair):
    parser = argparse.ArgumentParser(description=description)
    for name in ("artifacts", "stack-lock", "dtk-cuda-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--runtime-lock", type=Path)
    parser.add_argument("--dtk-openmp-sha256")
    parser.add_argument("--runtime-library-dir", type=Path, action="append", default=[])
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--pci-bdf", type=str.lower, required=True)
    parser.add_argument("--idle-vram-mib", type=int, required=True)
    parser.add_argument("--lock-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--hy-smi", default="hy-smi")
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("The Hygon device probe requires Linux")
    try:
        run_pair(args)
    except (KeyError, OSError, ValueError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"{error}\n")

