#!/usr/bin/env python3
"""Collect frozen-process MetaX A/A and independently verified A/B evidence."""

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace


def sha256(path):
    result = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def worker(plan, base, site):
    if "worker_cpu_list" in plan:
        observed = sorted(os.sched_getaffinity(0))
        require(observed == plan["worker_cpu_list"], "Worker CPU affinity changed")
        print("WORKER_CPU_AFFINITY " + json.dumps(observed), flush=True)
    probe = runpy.run_path(str(base / plan["probe"]))
    probe["run"].__globals__["WORKLOADS"] = (tuple(plan["workload"]),)
    require(probe["SCREEN_WARMUP_REQUESTS"] == plan["warmups"], "Warmup count changed")
    probe["run"](SimpleNamespace(
        site=site, device="metax", gpu=plan["gpu"], tp_peer_gpu=[], graph=False,
        model=base / plan["model"], lock=base / plan["model_lock"],
        extended_context=False, screen_requests=plan["timed_requests"],
    ))


def snapshot(plan, output, label):
    report = subprocess.check_output(["mx-smi", "-i", str(plan["gpu"])], text=True, timeout=12)
    (output / f"{label}.smi.log").write_text(report)
    policy = plan["device_policy"]
    require(all(text in report for text in policy), "Device or driver policy changed")
    row = next(line for line in report.splitlines() if plan["pci_bdf"] in line)
    fields = [part.strip() for part in row.strip().strip("|").split("|")]
    require(re.fullmatch(r"0%\s+Disabled", fields[3]) and "no process found" in report,
            f"C500 was occupied during {label}")


def arm(plan, output, label, site, env, expected_libraries):
    snapshot(plan, output, label + "-idle-first")
    time.sleep(2)
    snapshot(plan, output, label + "-idle-second")
    with (output / f"{label}.worker.log").open("x") as stream:
        subprocess.run(
            ["taskset", "-c", plan["cpu_affinity"], sys.executable, __file__,
             str(output / "plan.json"), "--worker", str(site)],
            check=True, stdout=stream, stderr=subprocess.STDOUT, env=env, timeout=150,
        )
    snapshot(plan, output, label + "-released")
    lines = (output / f"{label}.worker.log").read_text().splitlines()
    reports = [json.loads(line) for line in lines if line.startswith('{"status":')]
    require(len(reports) == 1, "Expected exactly one worker report")
    report = reports[0]
    require(report["status"] == "PUBLISHED_REQUESTS_COMPLETED" and not report["graph_requested"]
            and report["device"] == "metax" and report["gpu"] == plan["gpu"]
            and report["model_dtype"] == "bfloat16"
            and report["model_manifest"] == plan["model_manifest_sha256"]
            and report["model_lock_sha256"] == plan["model_lock_sha256"]
            and report["libraries"] == expected_libraries, "Worker identity or mode changed")
    one, = report["latency_screen"]
    workload = [one[key] for key in ("prompt_length", "batch", "decode_steps")]
    require(workload == plan["workload"], "Unexpected timed workload")
    timed = [row for row in one["samples"] if not row["warmup"]]
    require(len(timed) == plan["timed_requests"]
            and len(one["samples"]) == plan["timed_requests"] + plan["warmups"],
            "Incomplete request measurements")
    measurements = {
        metric: statistics.median(row[metric] for row in timed)
        for metric in plan["protocol"]["metrics"]
    }
    return measurements, report["requests"]


def admit_ab(plan, output, archive, receipt_path, receipt_sha256, result_sha256):
    from verify_metax_lm_dense_aa import verify_calibration

    require(archive.resolve() != output.resolve(), "Use independent A/A and A/B directories")
    require(sha256(receipt_path) == receipt_sha256, "A/A launch receipt bytes changed")
    receipt = json.loads(receipt_path.read_text())
    result_path = archive / "calibration-result.json"
    require(sha256(result_path) == result_sha256, "A/A result bytes changed")
    exit_code = int((archive / "exit-status").read_text())
    require(exit_code == 0, "Formal candidate timing requires a passing A/A archive")
    require(sha256(__file__) == receipt["controller_sha256"],
            "A/B must use the same frozen collector as A/A")
    require(json.loads((archive / "plan.json").read_text()) == plan,
            "A/B plan differs from the frozen A/A plan")
    require("regression_policy" not in plan["protocol"],
            "This campaign requires the strict no-confirmed-regression policy")
    result = verify_calibration(archive, receipt, exit_code)
    require(result["status"] == "PASS", "Independent A/A verification did not pass")
    old, new = plan["old_libraries"], plan["candidate_libraries"]
    require(old.keys() == new.keys() and old["libinfiniops.so"] != new["libinfiniops.so"],
            "Candidate must identify a different selected Ops library")
    for name in ("libinfinirt.so", "libinfiniccl.so"):
        require(old[name] == new[name], f"The fixed {name} must match")
    reference = json.loads((archive / "correctness-reference.json").read_text())
    return result, reference


def collect(plan, base, output, calibration=None, reference=None):
    require(Path(f"/sys/bus/pci/devices/{plan['pci_bdf']}/local_cpulist").read_text().strip()
            == plan.get("device_local_cpus", plan["cpu_affinity"]), "Device NUMA affinity changed")
    for cpu, siblings in plan.get("thread_siblings", {}).items():
        actual = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        require(actual.read_text().strip() == siblings, f"SMT topology changed for CPU {cpu}")
    for name, expected in plan["source_hashes"].items():
        require(sha256(base / name) == expected, f"Frozen source changed: {name}")
    for name, expected in plan["wheels"].items():
        require(sha256(base / name) == expected, f"Frozen wheel changed: {name}")
    stats = output / "performance.py"
    require(sha256(stats) == plan["statistics_sha256"], "Frozen statistics implementation changed")
    assess = runpy.run_path(str(stats))["assess"]
    require(sha256(base / plan["model_lock"]) == plan["model_lock_sha256"],
            "Frozen model lock changed")

    sites = {name: output / f"{name}-site" for name in ("left", "right")}
    libraries = dict.fromkeys(sites, plan["old_libraries"])
    for role, site in sites.items():
        is_candidate = calibration is not None and role == "right"
        artifact = "candidate_artifact" if is_candidate else "baseline_artifact"
        wheel, = [name for name, digest in plan["wheels"].items()
                  if digest == plan["protocol"][artifact]]
        if is_candidate:
            libraries[role] = plan["candidate_libraries"]
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-index",
                        "--target", str(site), str(base / wheel)], check=True, timeout=150)
    venues = [base / name for name in plan["python_paths"]]
    sys_libs = [base / name for name in plan["native_paths"]]
    env = os.environ.copy()
    for key in ("LD_PRELOAD", "CUDA_VISIBLE_DEVICES", "MACA_VISIBLE_DEVICES",
                "HIP_VISIBLE_DEVICES", "PYTHONHOME"):
        env.pop(key, None)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONPATH=os.pathsep.join(map(str, venues)))

    metrics = plan["protocol"]["metrics"]
    result = {name: [] for name in metrics}
    if reference is not None:
        write_json(output / "correctness-reference.json", reference)
    pair_number = 0
    for session in range(1, plan["sessions"] + 1):
        if session > 1:
            time.sleep(plan["inter_session_seconds"])
        sid = f"{'ab-' if calibration else ''}s{session:02d}"
        print(f"{stamp()} START {sid}", flush=True)
        snapshot(plan, output, f"{sid}-admission")
        for suffix, flag in (("clocks", "--show-clock"), ("power", "--show-power-mode")):
            with (output / f"{sid}-{suffix}.log").open("x") as stream:
                subprocess.run(["mx-smi", "-i", str(plan["gpu"]), flag],
                               stdout=stream, stderr=subprocess.STDOUT, timeout=12, check=True)
        for index in range(1, plan["pairs_per_session"] + 1):
            pair_number += 1
            run_id = f"{sid}-p{index:02d}"
            order = ("left", "right") if pair_number % 2 else ("right", "left")
            paired = {}
            for role in order:
                site = sites[role]
                env["LD_LIBRARY_PATH"] = os.pathsep.join(map(str, [site / "infinilm/_lib", *sys_libs]))
                paired[role], correctness = arm(
                    plan, output, f"{run_id}-{role}", site, env, libraries[role],
                )
                if reference is None:
                    reference = correctness
                    write_json(output / "correctness-reference.json", reference)
                require(reference == correctness, f"Logits, tokens or route changed: {run_id}/{role}")
            write_json(output / f"{run_id}.pair.json", {
                "session": sid, "run_id": run_id, "order": order, "medians_ns": paired, "time": stamp(),
            })
            for name in metrics:
                result[name].append({
                    "run_id": run_id, "baseline_session": sid, "candidate_session": sid,
                    "baseline": paired["left"][name], "candidate": paired["right"][name],
                })
            print(f"{stamp()} COMPLETE {run_id}", flush=True)
    baseline = plan["protocol"]["baseline_artifact"]
    if calibration is None:
        stem = "calibration"
        document = {"schema_version": 1, "phase": "calibrate", "protocol": plan["protocol"],
                    "baseline_artifact": baseline, "candidate_artifact": baseline, "samples": result}
    else:
        stem = "evaluation"
        document = {"schema_version": 1, "phase": "evaluate",
                    "frozen_protocol": calibration["frozen_protocol"],
                    "protocol_fingerprint": calibration["protocol_fingerprint"],
                    "baseline_artifact": baseline,
                    "candidate_artifact": plan["protocol"]["candidate_artifact"], "samples": result}
    write_json(output / f"{stem}.json", document)
    summary = assess(document)
    write_json(output / f"{stem}-result.json", summary)
    print(f"{stamp()} {stem.upper()} {summary['status']}", flush=True)
    return 0 if summary["status"] == "PASS" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--aa-archive", type=Path)
    parser.add_argument("--aa-launch-receipt", type=Path)
    parser.add_argument("--aa-launch-sha256")
    parser.add_argument("--aa-result-sha256")
    args = parser.parse_args()
    output = args.plan.resolve().parent
    plan = json.loads(args.plan.read_text())
    base = Path(plan["base"])
    if args.worker:
        worker(plan, base, args.worker)
        return 0
    aa = (args.aa_archive, args.aa_launch_receipt, args.aa_launch_sha256, args.aa_result_sha256)
    if any(aa) and not all(aa):
        parser.error("A/B requires the A/A archive, launch receipt and both pinned SHA-256 values")
    require(sha256(__file__) == (output / "controller.sha256").read_text().strip(),
            "Frozen controller changed")
    calibration, reference = admit_ab(plan, output, *aa) if all(aa) else (None, None)
    import fcntl

    with ((base / f".c500-{plan['gpu']}-conformance-lock").open("a") as formal,
          (base / "gemm-health-device-test.lock").open("a") as integration):
        for lock in (formal, integration):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if calibration is not None:
            write_json(output / "aa-admission.json", {
                "protocol_fingerprint": calibration["protocol_fingerprint"],
                "launch_receipt_sha256": args.aa_launch_sha256,
                "calibration_result_sha256": args.aa_result_sha256,
            })
        return collect(plan, base, output, calibration, reference)


if __name__ == "__main__":
    raise SystemExit(main())
