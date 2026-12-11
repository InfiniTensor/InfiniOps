#!/usr/bin/env python3
"""Run the locked FP32 InfiniLM smoke pair on one idle Hygon device."""

import argparse
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time
from zipfile import BadZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conformance.baseline_build import _run
from conformance.runtime_libraries import read_runtime_lock, verify_runtime_paths
from conformance.sources import sha256_file, write_json_new
from tools import verify_hygon_lm_pair as pair


PROBE = Path(__file__).resolve().with_name("probe_metax_lm_checkpoint.py")


def find_smi_card(report, bdf):
    pair.require(isinstance(report, dict), "Hygon SMI did not report a PCI bus map")
    cards = [
        int(name[4:]) for name, row in report.items()
        if re.fullmatch(r"card[0-9]+", name) and isinstance(row, dict)
        and str(row.get("PCI Bus", "")).strip().lower() == bdf
    ]
    pair.require(len(cards) == 1, f"Hygon SMI must report exactly one card for PCI {bdf}")
    return cards[0]


def require_idle(report, smi_card, bdf, idle_vram_mib):
    try:
        row = report[f"card{smi_card}"]
        actual_bdf = row["PCI Bus"].strip().lower()
        use = Decimal(row["HCU use (%)"])
        used_mib = int(row["vram Total Used Memory (MiB)"])
    except (KeyError, TypeError, ValueError, AttributeError, InvalidOperation) as error:
        raise ValueError("Hygon SMI did not report the physical card and its occupancy") from error
    pair.require(actual_bdf == bdf, f"Hygon SMI selected {actual_bdf}, expected {bdf}")
    pair.require(use.is_finite() and use == 0 and 0 <= used_mib <= idle_vram_mib,
                 f"Hygon SMI card {smi_card} is outside its idle baseline: {use}% and {used_mib} MiB")


def query_smi(args, name, options, env):
    command = [args.hy_smi, *options, "--json"]
    run = subprocess.run(command, capture_output=True, text=True, timeout=20,
                         cwd=args.output, env=env)
    write_json_new(args.output / f"{name}.json", {
        "timestamp_ns": time.time_ns(), "command": command, "exit": run.returncode,
        "stdout": run.stdout, "stderr": run.stderr,
    })
    pair.require(run.returncode == 0, f"Hygon SMI failed when recording {name}")
    return json.loads(run.stdout)


def snapshot(args, name, smi_card, env):
    report = query_smi(args, name, ["-d", str(smi_card), "--showbus", "--showmeminfo",
                                   "vram", "--showuse"], env)
    require_idle(report, smi_card, args.pci_bdf, args.idle_vram_mib)


@contextmanager
def card_lock(directory, bdf):
    import fcntl

    filename = directory / f"infiniops-hygon-{bdf}.lock"
    fd = os.open(filename, os.O_RDONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o644)
    try:
        pair.require(stat.S_ISREG(os.fstat(fd).st_mode), f"Invalid Hygon lock: {filename}")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Another InfiniOps check holds {filename}") from error
        yield
    finally:
        os.close(fd)


def run_pair(args):
    preflight = pair.preflight(args.run_dir, args.ops)
    fixture = pair.verify_fixture(args.run_dir)
    stack, _ = pair.load_hygon_stack_lock(args.run_dir / "hygon-stack.lock.json")
    for library in ("libcudart.so.12", "libcublas.so.12"):
        path = (args.dtk_cuda_root / "lib64" / library).resolve(strict=True)
        pair.require(sha256_file(path) == stack[library], f"Target DTK differs from lock: {library}")
    paths = [args.dtk_cuda_root / "lib64", *args.runtime_library_dir]
    env = dict(os.environ, LD_BIND_NOW="1", LD_LIBRARY_PATH=os.pathsep.join(map(str, paths)))
    env.pop("LD_PRELOAD", None)

    runtime_lock_data = args.runtime_lock.read_bytes() if args.runtime_lock is not None else None
    if runtime_lock_data is not None:
        locked = read_runtime_lock(runtime_lock_data)
        files = {str(Path(entry["path"]).resolve(strict=True)) for entry in locked.values()}
        verify_runtime_paths(files, locked)
    args.output.mkdir()
    preflight["fixture_manifest_sha256"] = fixture
    if runtime_lock_data is not None:
        runtime_lock = args.output / pair.RUNTIME_LOCK_NAME
        runtime_lock.write_bytes(runtime_lock_data)
        preflight["vendor_runtime_lock_sha256"] = sha256_file(runtime_lock)
    write_json_new(args.output / "preflight.json", preflight)
    with card_lock(args.lock_dir, args.pci_bdf):
        bus_map = query_smi(args, "smi-bus-map", ["--showbus"], env)
        smi_card = find_smi_card(bus_map, args.pci_bdf)
        for arm in ("old", "new"):
            snapshot(args, f"{arm}-before-1", smi_card, env)
            time.sleep(3)
            snapshot(args, f"{arm}-before-2", smi_card, env)
            command = [
                "nice", "-n", "10", sys.executable, "-I", "-B", str(PROBE),
                "--device", "hygon", "--gpu", str(args.gpu), "--hygon-pci-bdf", args.pci_bdf,
                "--hygon-dtk-cuda-root", str(args.dtk_cuda_root),
                "--hygon-stack-lock", str(args.run_dir / "hygon-stack.lock.json"),
                "--site", str(args.run_dir / f"{arm}-site"), "--model", str(args.run_dir / "model"),
                "--prompt-length", "1", "--decode-steps", "4",
                "--logits-output", str(args.output / f"{arm}-logits.bin"),
            ]
            if args.graph:
                command.append("--graph")
            if runtime_lock_data is not None:
                command.extend(["--hygon-runtime-lock", str(runtime_lock)])
            result = _run(command, cwd=args.output, env=env, log_path=args.output / f"{arm}-smoke.log",
                          timeout=180)
            (args.output / f"{arm}-smoke.exit").write_text(f"{result['returncode']}\n")
            time.sleep(3)
            snapshot(args, f"{arm}-after", smi_card, env)
    result = pair.compare(args.run_dir, args.output, gpu=args.gpu, bdf=args.pci_bdf,
                          graph=args.graph, expected_ops=args.ops)
    pair.require(result["fixture_manifest_sha256"] == fixture, "Checkpoint changed during device smoke")
    for key in ("wheel_sha256", "installed_manifest_sha256"):
        pair.require(result[key] == {arm: info[key] for arm, info in preflight["arms"].items()},
                     f"Wheel pair changed during device smoke: {key}")
    pair.require(result["device_admission"]["stack_lock_sha256"] == preflight["stack_lock_sha256"],
                 "Stack lock changed during device smoke")
    if runtime_lock_data is not None:
        pair.require(result.get("vendor_runtime_lock_sha256") == preflight["vendor_runtime_lock_sha256"],
                     "Vendor runtime lock changed during device smoke")
    result["smi_admission"] = {
        "pci_bdf": args.pci_bdf,
        "smi_card": smi_card,
        "bus_map_sha256": sha256_file(args.output / "smi-bus-map.json"),
    }
    result["idle_snapshot_sha256"] = {
        name: sha256_file(args.output / name)
        for arm in ("old", "new")
        for name in (f"{arm}-before-1.json", f"{arm}-before-2.json", f"{arm}-after.json")
    }
    write_json_new(args.output / "pair.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Restored wheel and model directory")
    parser.add_argument("--output", type=Path, required=True, help="New evidence directory")
    parser.add_argument("--gpu", type=int, required=True, help="DTK runtime ordinal inside the process")
    parser.add_argument("--pci-bdf", type=str.lower, required=True)
    parser.add_argument("--idle-vram-mib", type=int, required=True)
    parser.add_argument("--dtk-cuda-root", type=Path, required=True)
    parser.add_argument("--runtime-library-dir", type=Path, action="append", default=[])
    parser.add_argument("--runtime-lock", type=Path, help="Frozen vendor DSO paths and SHA-256 values for both arms")
    parser.add_argument("--old-ops-sha256", required=True)
    parser.add_argument("--new-ops-sha256", required=True)
    parser.add_argument("--hy-smi", default="hy-smi")
    parser.add_argument("--lock-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Hygon device smoke requires Linux")
    if args.gpu < 0 or args.idle_vram_mib < 0 or not pair.FULL_PCI_BDF.fullmatch(args.pci_bdf):
        parser.error("Expected nonnegative device and idle VRAM values and a full PCI address")
    args.ops = {"old": args.old_ops_sha256, "new": args.new_ops_sha256}
    if len(set(args.ops.values())) != 2 or not all(re.fullmatch(r"[0-9a-f]{64}", d) for d in args.ops.values()):
        parser.error("Expected two distinct fixed Ops SHA-256 values")
    args.run_dir = args.run_dir.resolve()
    args.output = Path(os.path.abspath(args.output))
    if not all(path.is_absolute() and path.is_dir()
               for path in (args.dtk_cuda_root, args.lock_dir, *args.runtime_library_dir)):
        parser.error("DTK, loader, and lock directories must be existing absolute paths")
    try:
        print(json.dumps(run_pair(args)))
    except (ValueError, OSError, KeyError, TypeError, BadZipFile, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"Hygon device smoke failed: {error}\n")


if __name__ == "__main__":
    main()
