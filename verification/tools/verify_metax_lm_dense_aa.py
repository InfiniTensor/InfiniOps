#!/usr/bin/env python3
"""Recompute MetaX A/A calibration and optionally verify its finished A/B run."""

import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import runpy
import statistics


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def matches_statistics(expected, archived):
    if isinstance(expected, dict):
        return (isinstance(archived, dict) and expected.keys() == archived.keys()
                and all(matches_statistics(expected[key], archived[key]) for key in expected))
    if isinstance(expected, float):
        return isinstance(archived, float) and math.isclose(expected, archived, abs_tol=1e-12)
    return expected == archived


def verify_device_snapshots(archive, label, plan):
    for phase in ("idle-first", "idle-second", "released"):
        snapshot = (archive / f"{label}-{phase}.smi.log").read_text(encoding="utf-8")
        require(all(value in snapshot for value in plan["device_policy"]),
                f"{label}/{phase}: device policy mismatch")
        entry = next(row for row in snapshot.splitlines() if plan["pci_bdf"] in row)
        utilization = entry.strip().strip("|").split("|")[3].strip()
        require(re.fullmatch(r"0%\s+Disabled", utilization) and "no process found" in snapshot,
                f"{label}/{phase}: unexpected GPU occupancy")


def verify_arm(archive, label, plan, reference, expected_libraries):
    report = (archive / f"{label}.worker.log").read_text(encoding="utf-8")
    if "worker_cpu_list" in plan:
        prefix = "WORKER_CPU_AFFINITY "
        affinity, = [json.loads(line[len(prefix):]) for line in report.splitlines()
                     if line.startswith(prefix)]
        require(affinity == plan["worker_cpu_list"], f"{label}: worker CPU affinity changed")
    raw, = [json.loads(line) for line in report.splitlines() if line.startswith('{"status":')]
    require(raw["status"] == "PUBLISHED_REQUESTS_COMPLETED" and raw["device"] == "metax"
            and raw["gpu"] == plan["gpu"] and not raw["graph_requested"]
            and raw["model_dtype"] == plan["dtype"] and raw["libraries"] == expected_libraries
            and raw["model_manifest"] == plan["model_manifest_sha256"]
            and raw["model_lock_sha256"] == plan["model_lock_sha256"]
            and raw["requests"] == reference, f"{label}: provenance or correctness mismatch")
    one, = raw["latency_screen"]
    require([one[key] for key in ("prompt_length", "batch", "decode_steps")] == plan["workload"],
            f"{label}: workload mismatch")
    samples = one["samples"]
    warmups, timed = plan["warmups"], plan["timed_requests"]
    require([row["warmup"] for row in samples] == [True] * warmups + [False] * timed,
            f"{label}: unexpected warmup or timed sample counts")
    require(all(row["request_ns"] == row["prefill_ns"] + row["decode_ns"] for row in samples),
            f"{label}: unexpected timing boundary")
    verify_device_snapshots(archive, label, plan)
    return {name: statistics.median(row[name] for row in samples[warmups:])
            for name in plan["protocol"]["metrics"]}


def verify_pairs(archive, plan, reference, prefix, libraries):
    sessions = plan["sessions"]
    count = plan["pairs_per_session"]
    metrics = plan["protocol"]["metrics"]
    rebuilt = {name: [] for name in metrics}
    controller = (archive / "controller.log").read_text(encoding="utf-8")
    seen = set()
    for session in range(1, sessions + 1):
        sid = f"{prefix}s{session:02d}"
        clock = (archive / f"{sid}-clocks.log").read_text(encoding="utf-8")
        power = (archive / f"{sid}-power.log").read_text(encoding="utf-8")
        require(plan["pci_bdf"] in clock and plan["pci_bdf"] in power and "XCORE" in clock,
                f"{sid}: missing device clock or power identification")
        require(re.search(r"^\s+mode\s+: Normal\s*$", power, re.MULTILINE), f"{sid}: power mode changed")
        start, = re.findall(rf"^(\S+) START {sid}$", controller, re.MULTILINE)
        starts = datetime.datetime.fromisoformat(start)
        if session > 1:
            require((starts - ended).total_seconds() >= plan["inter_session_seconds"],
                    f"{sid}: session separation was too short")
        for index in range(1, count + 1):
            run_id = f"{sid}-p{index:02d}"
            seen.add(f"{run_id}.pair.json")
            pair = read(archive / f"{run_id}.pair.json")
            number = (session - 1) * count + index
            order = ["left", "right"] if number % 2 else ["right", "left"]
            require(pair["run_id"] == run_id and pair["session"] == sid and pair["order"] == order,
                    f"{run_id}: incorrect pair labels or order")
            measurements = {role: verify_arm(archive, f"{run_id}-{role}", plan, reference, libraries[role])
                            for role in order}
            require(pair["medians_ns"] == measurements, f"{run_id}: incorrect arm medians")
            for name in metrics:
                rebuilt[name].append({
                    "run_id": run_id, "baseline_session": sid, "candidate_session": sid,
                    "baseline": measurements["left"][name], "candidate": measurements["right"][name],
                })
        end, = re.findall(rf"^(\S+) COMPLETE {run_id}$", controller, re.MULTILINE)
        ended = datetime.datetime.fromisoformat(end)
    require(seen == {path.name for path in archive.glob("*.pair.json")}, "Unexpected extra pairs")
    return rebuilt


def verify_frozen_inputs(archive, launch, plan):
    pinned_files = {"plan.json": launch["protocol_sha256"], "controller.py": launch["controller_sha256"],
                    "performance.py": plan["statistics_sha256"]}
    for name, expected in pinned_files.items():
        require(digest(archive / name) == expected, f"Frozen file hash mismatch: {name}")


def recompute_calibration(stats, document, recorded):
    expected = stats["assess"](document)
    observed = dict(recorded)
    comparable = dict(expected)
    if expected["status"] == "PASS":
        comparable.pop("protocol_fingerprint")
        fingerprint = observed.pop("protocol_fingerprint")
        require(fingerprint == stats["_fingerprint"](observed["frozen_protocol"]),
                "Archived protocol fingerprint mismatch")
    # libm differences between the collection and review hosts can affect the last bits.
    require(matches_statistics(comparable, observed), "Calibration verdict mismatch")
    return expected


def verify_calibration(archive, launch, exit_code):
    plan = read(archive / "plan.json")
    verify_frozen_inputs(archive, launch, plan)
    require((archive / "frozen-at-utc").read_text().strip() == launch["run"]["frozen_at_utc"],
            "Archived freeze timestamp differs from the launch receipt")
    reference = read(archive / "correctness-reference.json")
    libraries = dict.fromkeys(("left", "right"), plan["old_libraries"])
    rebuilt = verify_pairs(archive, plan, reference, "", libraries)
    baseline = plan["protocol"]["baseline_artifact"]
    calibration = {"schema_version": 1, "phase": "calibrate", "protocol": plan["protocol"],
                   "baseline_artifact": baseline, "candidate_artifact": baseline, "samples": rebuilt}
    require(calibration == read(archive / "calibration.json"), "Calibration raw sample mismatch")
    stats = runpy.run_path(str(archive / "performance.py"))
    recorded = read(archive / "calibration-result.json")
    recompute_calibration(stats, calibration, recorded)
    require(exit_code == (0 if recorded["status"] == "PASS" else 2), "Calibration exit code mismatch")
    return recorded


def verify_evaluation(archive, evaluation, receipt_path, calibration, exit_code):
    require(calibration["status"] == "PASS", "Formal A/B requires passing A/A calibration")
    plan = read(archive / "plan.json")
    verify_frozen_inputs(evaluation, read(receipt_path), plan)
    admission = {
        "protocol_fingerprint": calibration["protocol_fingerprint"],
        "launch_receipt_sha256": digest(receipt_path),
        "calibration_result_sha256": digest(archive / "calibration-result.json"),
    }
    require(read(evaluation / "aa-admission.json") == admission, "A/A admission receipt mismatch")
    require("regression_policy" not in plan["protocol"], "Expected the strict regression policy")
    old, new = plan["old_libraries"], plan["candidate_libraries"]
    require(old.keys() == new.keys() and old["libinfiniops.so"] != new["libinfiniops.so"],
            "Candidate must identify a different selected Ops library")
    for name in ("libinfinirt.so", "libinfiniccl.so"):
        require(old[name] == new[name], f"The fixed {name} must match")
    reference = read(archive / "correctness-reference.json")
    require(reference == read(evaluation / "correctness-reference.json"),
            "Correctness reference changed between A/A and A/B")
    samples = verify_pairs(evaluation, plan, reference, "ab-", {"left": old, "right": new})
    document = {
        "schema_version": 1, "phase": "evaluate",
        "frozen_protocol": calibration["frozen_protocol"],
        "protocol_fingerprint": calibration["protocol_fingerprint"],
        "baseline_artifact": plan["protocol"]["baseline_artifact"],
        "candidate_artifact": plan["protocol"]["candidate_artifact"],
        "samples": samples,
    }
    require(document == read(evaluation / "evaluation.json"), "Evaluation raw sample mismatch")
    stats = runpy.run_path(str(evaluation / "performance.py"))
    local_calibration = recompute_calibration(stats, read(archive / "calibration.json"), calibration)
    # The statistician re-derives and fingerprints A/A on this host. Rebind only
    # the inputs to the local call; keep the archived protocol and result intact.
    expected = stats["assess"](dict(
        document, frozen_protocol=local_calibration["frozen_protocol"],
        protocol_fingerprint=local_calibration["protocol_fingerprint"],
    ))
    require(expected["status"] != "INVALID", "Local evaluation rejected the frozen sample design")
    require(expected["protocol_fingerprint"] == local_calibration["protocol_fingerprint"],
            "Local evaluation protocol fingerprint mismatch")
    expected["protocol_fingerprint"] = document["protocol_fingerprint"]
    recorded = read(evaluation / "evaluation-result.json")
    require(matches_statistics(expected, recorded), "Evaluation verdict mismatch")
    require(exit_code == (0 if recorded["status"] == "PASS" else 2), "Evaluation exit code mismatch")
    return recorded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Local copy of the completed run logs and protocol")
    parser.add_argument("launch_receipt", type=Path, help="Trusted launch receipt from the workspace")
    parser.add_argument("--evaluation", type=Path, help="Directory of the formal A/B collection")
    args = parser.parse_args()
    status_file = args.archive / "exit-status"
    if not status_file.is_file():
        print(json.dumps({"status": "AA_PENDING"}))
        return 3
    try:
        exit_code = int(status_file.read_text().strip())
        if exit_code not in (0, 2):
            print(json.dumps({"status": "AA_COLLECTION_FAILED", "exit_code": exit_code}))
            return 1
        result = verify_calibration(args.archive, read(args.launch_receipt), exit_code)
        if args.evaluation is not None:
            require(result["status"] == "PASS", "Formal A/B requires passing A/A calibration")
            evaluation_status = args.evaluation / "exit-status"
            if not evaluation_status.is_file():
                print(json.dumps({"status": "AB_PENDING"}))
                return 3
            exit_code = int(evaluation_status.read_text().strip())
            if exit_code not in (0, 2):
                print(json.dumps({"status": "AB_COLLECTION_FAILED", "exit_code": exit_code}))
                return 1
            result = verify_evaluation(args.archive, args.evaluation, args.launch_receipt, result, exit_code)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if result["status"] == "PASS" else 2
    except (OSError, ArithmeticError, TypeError, KeyError, ValueError, IndexError, StopIteration) as error:
        parser.exit(1, f"Invalid run archive: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
