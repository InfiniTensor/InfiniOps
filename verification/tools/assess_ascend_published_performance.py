#!/usr/bin/env python3
"""Validate raw Ascend process pairs and apply the frozen release statistics."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import runpy
from statistics import median
import subprocess


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write("\n")


def verify_occupancy(directory):
    for check in (1, 2):
        require("No process in device." in (directory / f"process-{check}.log").read_text(),
                f"NPU not idle for {directory.name}")
        usage = (directory / f"usage-{check}.log").read_text()
        for kind in ("Aicore", "Aivector", "Aicpu"):
            require(re.search(rf"{kind} Usage Rate\(%\)\s*:\s*0\s*$", usage, re.MULTILINE),
                    f"NPU usage visible during admission for {directory.name}")
    require((directory / "owner.log").stat().st_size == 0, f"NPU has an owner for {directory.name}")


def process_report(path, role, plan, plan_sha):
    require((path / "exit-code").read_text().strip() == "0", f"Process failed: {path.name}")
    verify_occupancy(path)
    lines = (path / "run.log").read_text(encoding="utf-8").splitlines()
    report, = (json.loads(line) for line in lines if line.startswith('{"status": "COMPLETED"'))
    expected = {
        "artifact": role, "plan_sha256": plan_sha, "model_manifest_sha256": plan["model_manifest_sha256"],
        "model_lock_sha256": plan["model_lock_sha256"], "libraries": plan["artifacts"][role]["libraries"],
        "device": plan["device"], "dtype": plan["workload"]["precision"],
    }
    require(all(report[key] == value for key, value in expected.items()), f"Identity changed: {path.name}")
    measured, = report["measurements"]
    verified, = report["correctness"]
    workload = plan["workload"]
    require((measured["batch"], measured["prompt_length"], measured["decode_steps"])
            == (workload["batch"], workload["prefill_tokens"], workload["decode_steps"]),
            f"Timing workload changed: {path.name}")
    require(len(verified["steps"]) == workload["decode_steps"] + 1
            and all(step["execution"]["mode"] == "eager" and len(step["logits_sha256"]) == 64
                    for step in verified["steps"]), f"Incomplete correctness: {path.name}")
    samples = measured["samples"]
    expected_flags = [True] * plan["warmups"] + [False] * plan["timed_requests"]
    require([sample["warmup"] for sample in samples] == expected_flags, f"Warmups shifted: {path.name}")
    for sample in samples:
        require(set(sample) == {"warmup", *plan["metrics"]}
                and all(type(sample[key]) is int and sample[key] > 0 for key in plan["metrics"])
                and sample["prefill_ns"] + sample["decode_ns"] == sample["request_ns"],
                f"Invalid sample: {path.name}")
    timed = samples[plan["warmups"]:]
    timings = {key: median(sample[key] for sample in timed) for key in plan["metrics"]}
    return report["worker_pid"], report["correctness"], timings


def paired_samples(root, plan, plan_sha, count, phase):
    manifest = root / "raw-run-logs.sha256"
    subprocess.run(["sha256sum", "-c", "--quiet", manifest.name], cwd=root, check=True)
    target_sessions, leftover = divmod(count, plan["pairs_per_session"])
    require(leftover == 0 and target_sessions >= plan["aa_initial_sessions"], "Incomplete session schedule")
    previous_end = None
    for index in range(target_sessions):
        timestamps = [(root / f"session-{index}-{which}.txt").read_text().strip()
                      for which in ("start", "end")]
        start, end = [datetime.fromisoformat(value.replace("Z", "+00:00")) for value in timestamps]
        require(start < end and (previous_end is None
                                or (start - previous_end).total_seconds() >= plan["session_gap_seconds"]),
                f"Session {index} timing changed")
        previous_end = end
    expected = {f"pair-{pair:03d}-slot-{slot}" for pair in range(count) for slot in (0, 1)}
    require({path.name for path in root.glob("pair-*-slot-*")} == expected, "Process set differs from frozen plan")
    manifest_files = {line.split(maxsplit=1)[1] for line in manifest.read_text().splitlines()}
    for name in expected:
        required = {f"{name}/{leaf}" for leaf in ("run.log", "exit-code", "owner.log", "process-1.log",
                                                   "process-2.log", "usage-1.log", "usage-2.log")}
        require(required.issubset(manifest_files), f"Missing raw evidence for {name}")

    pids, reference = set(), None
    samples = {name: [] for name in plan["metrics"]}
    for pair in range(count):
        order = ("baseline", "baseline") if phase == "aa" else ("baseline", "candidate")
        if phase == "ab" and pair % 2:
            order = order[::-1]
        observations = []
        for slot, role in enumerate(order):
            path = root / f"pair-{pair:03d}-slot-{slot}"
            pid, correctness, timings = process_report(path, role, plan, plan_sha)
            require(type(pid) is int and pid > 0 and pid not in pids, f"Process reused: {path.name}")
            pids.add(pid)
            if reference is None:
                reference = correctness
            require(reference == correctness, f"Logits, tokens or execution route diverged: {path.name}")
            observations.append(timings)
        if phase == "ab" and pair % 2:
            observations.reverse()
        session = f"s{pair // plan['pairs_per_session']:02d}"
        for metric in samples:
            samples[metric].append({"run_id": f"{phase}-{pair:03d}", "baseline_session": session,
                                    "candidate_session": session, "baseline": observations[0][metric],
                                    "candidate": observations[1][metric]})
    return samples, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--statistics", type=Path, required=True)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--output-dir", type=Path,
                        help="Write assessment files to a separate directory, for example after extending A/A")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--calibration-sha256")
    args = parser.parse_args()
    root = args.root
    plan = read(root / "plan.json")
    plan_sha = sha256(root / "plan.json")
    require(sha256(args.statistics) == plan["statistics_sha256"], "Statistics implementation changed")
    require(args.pairs in (plan["aa_initial_pairs"], plan["aa_extension_total_pairs"]), "Unexpected pair count")
    require(bool(args.calibration) == bool(args.calibration_sha256), "Calibration and SHA-256 must be paired")
    phase = "ab" if args.calibration else "aa"
    samples, reference = paired_samples(root, plan, plan_sha, args.pairs, phase)
    ids = {key: item["wheel_sha256"] for key, item in plan["artifacts"].items()}
    protocol = {"protocol_id": plan_sha, "baseline_artifact": ids["baseline"],
                "candidate_artifact": ids["candidate"], "metrics": plan["metrics"],
                "log_ratio_model": "independent_normal", "family_confidence": plan["family_confidence"]}
    assess = runpy.run_path(str(args.statistics))["assess"]
    document = {"schema_version": 1, "baseline_artifact": ids["baseline"], "samples": samples}
    if args.calibration:
        require(sha256(args.calibration) == args.calibration_sha256, "Saved calibration changed")
        calibration = read(args.calibration)
        frozen = calibration["frozen_protocol"]
        require(calibration["status"] == "PASS" and frozen["protocol"] == protocol
                and all(len(rows) == args.pairs for rows in frozen["aa_samples"].values()),
                "A/B must use the admitted frozen A/A protocol and sample count")
        require(read(args.calibration.parent / "correctness-reference.json") == reference,
                "A/B logits, tokens or execution route differ from the calibrated baseline")
        document.update(phase="evaluate", frozen_protocol=frozen, candidate_artifact=ids["candidate"],
                        protocol_fingerprint=calibration["protocol_fingerprint"])
    else:
        document.update(phase="calibrate", protocol=protocol, candidate_artifact=ids["baseline"])
    output = args.output_dir if args.output_dir is not None else root
    if args.output_dir is not None:
        output.mkdir(parents=True, exist_ok=True)
    write(output / "correctness-reference.json", reference)
    write(output / f"{phase}-assessment-input.json", document)
    result = assess(document)
    write(output / f"{phase}-assessment.json", result)
    print(json.dumps({"status": result["status"], "phase": phase, "pairs": args.pairs}, allow_nan=False))
    return int(result["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
