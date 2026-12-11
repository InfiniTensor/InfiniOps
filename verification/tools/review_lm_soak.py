#!/usr/bin/env python3
"""Audit frozen InfiniLM soak sessions and compare sampled memory."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_lm_async_service import OPS_LIBRARY, read, require, write


HOURS = {"baseline": 24, "candidate": 72}
TERMINAL_STATUS = "SOAK_DURATION_AND_TOKEN_CHECKS_COMPLETE_MEMORY_REVIEW_REQUIRED"


def sha256(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def schedule(plan):
    (dense,) = plan["groups"]["continuous_tp2"]
    rotation = plan["groups"]["single_card_rotation"]
    require(len(rotation) == 4 and len({p["id"] for p in [dense, *rotation]}) == 5,
            "Expected a TP2 profile and four distinct rotation profiles")
    workload = plan["workload"]
    seconds = workload["single_card_session_seconds"]
    result = {}
    for role, hours in HOURS.items():
        duration = workload[role]
        repetitions = duration["single_card_rotations"]
        dense_seconds = duration["dense_tp2_seconds"]
        require(all(type(n) is int and n > 0 for n in (seconds, repetitions, dense_seconds)),
                f"Invalid {role} schedule")
        items = [(dense, dense_seconds), *((p, seconds) for p in rotation * repetitions)]
        require(sum(n for _, n in items) == hours * 3600, f"Wrong {role} hours")
        result[role] = items
    return result


def audit_samples(path, report, workload, devices):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    require(len(rows) >= 3 and rows[0]["phase"] == "loaded" and rows[1]["phase"] == "warm"
            and rows[-1]["phase"] == "complete" and all(
                row["phase"] == "running" for row in rows[2:-1]), "Invalid memory sample phases")
    counts = ("active_s", "requests", "tokens")
    require(all(all(row[field] == 0 for field in counts) for row in rows[:2]),
            "Invalid initial sample counters")
    for row in rows:
        require(set(row["gpu_mib"]) == devices and all(
            type(value) is int and value >= 0 for value in row["gpu_mib"].values())
            and type(row["rss_kib"]) is int and row["rss_kib"] > 0,
            "Invalid device memory or process RSS sample")
        require(type(row["active_s"]) in (int, float) and math.isfinite(row["active_s"])
                and all(type(row[count]) is int for count in counts[1:]), "Invalid soak counters")
    warm_and_active = rows[1:]
    requests_per_cycle = sum(len(wave) for wave in workload)
    tokens_per_cycle = sum(limit for wave in workload for _, limit in wave)
    for before, after in zip(warm_and_active, warm_and_active[1:]):
        require(all(after[key] > before[key] for key in counts), "Soak counters stopped or reversed")
        cycles, remainder = divmod(after["requests"], requests_per_cycle)
        require(remainder == 0 and after["tokens"] == cycles * tokens_per_cycle,
                "Soak counters do not match the frozen workload")
    last = rows[-1]
    require((last["active_s"], last["requests"], last["tokens"]) ==
            (report["elapsed_s"], report["requests"], report["output_tokens"])
            and last["requests"] == report["cycles"] * requests_per_cycle,
            "Last sample does not match the worker receipt")
    return rows


def memory_window(rows, horizon):
    chosen = [row for row in rows if row["active_s"] <= horizon]
    warm, last = chosen[0], chosen[-1]
    return {
        "samples_including_warm": len(chosen),
        "last_active_s": last["active_s"],
        "max_sample_gap_s": max((b["active_s"] - a["active_s"]
                                  for a, b in zip(chosen, chosen[1:])), default=0),
        "gpu_peak_mib": {uuid: max(row["gpu_mib"][uuid] for row in chosen)
                         for uuid in warm["gpu_mib"]},
        "gpu_end_minus_warm_mib": {uuid: last["gpu_mib"][uuid] - warm["gpu_mib"][uuid]
                                   for uuid in warm["gpu_mib"]},
        "rss_peak_kib": max(row["rss_kib"] for row in chosen),
        "rss_end_minus_warm_kib": last["rss_kib"] - warm["rss_kib"],
    }


def review(root, expected_plan_sha256):
    plan_file, status_file = root / "frozen-plan.json", root / "status.json"
    require(sha256(plan_file) == expected_plan_sha256, "Frozen soak plan hash mismatch")
    plan, status = read(plan_file), read(status_file)
    require(status["status"] == TERMINAL_STATUS and status["plan_sha256"] == expected_plan_sha256
            and status["planned_active_hours"] == HOURS,
            "No completed 24 h/72 h soak for this plan")
    require(plan["ops_sha256"]["baseline"] != plan["ops_sha256"]["candidate"],
            "Baseline and candidate Ops must differ")
    require(status["candidate_ops_sha256"] == plan["ops_sha256"]["candidate"],
            "Candidate Ops differs between status and the frozen plan")
    require(set(status["versions"]) == set(HOURS), "Unexpected soak artifact roles")
    histories = {role: defaultdict(list) for role in HOURS}
    oracles = {}
    observed = {}
    for role, sessions in schedule(plan).items():
        version = status["versions"][role]
        require(len(version["sessions"]) == len(sessions), f"Missing {role} sessions")
        records = []
        for ordinal, ((profile, minimum), summary) in enumerate(zip(sessions, version["sessions"])):
            name = profile["id"]
            folder = root / role / f"{ordinal:03d}-{name}"
            report_file, samples_file, job_file = (folder / filename for filename in
                                                   ("report.json", "samples.jsonl", "worker.json"))
            require(summary["profile"] == name and summary["report_sha256"] == sha256(report_file)
                    and summary["samples_sha256"] == sha256(samples_file),
                    f"Session receipt differs for {role}/{ordinal}")
            report, job = read(report_file), read(job_file)
            require(report["status"] == "SOAK_WORKER_COMPLETED" and report["profile"] == name
                    and report["input_sha256"] == sha256(job_file)
                    and report["samples_sha256"] == summary["samples_sha256"]
                    and job["seconds"] == minimum and job["profile"] == profile
                    and report["elapsed_s"] == summary["active_s"] >= minimum
                    and report["requests"] == summary["requests"]
                    and report["output_tokens"] == summary["output_tokens"],
                    f"Incomplete or unbound session for {role}/{ordinal}")
            ops = plan["ops_sha256"][role]
            project = report["library_identity"]["project"]
            require(job["manifest"]["native_files"][OPS_LIBRARY] == project[OPS_LIBRARY]["sha256"] == ops,
                    f"Session loaded the wrong Ops for {role}/{ordinal}")
            oracle = oracles.get(name)
            require(job["baseline_oracle"] == oracle and (role == "baseline" or oracle is not None)
                    and (oracle is None or report["oracle"] == oracle),
                    f"Token oracle differs for {role}/{ordinal}")
            oracles[name] = report["oracle"]
            devices = {device["uuid"] for device in job["gpu_identity"].values()}
            require(len(devices) == profile["options"]["tensor_parallel_size"],
                    f"Invalid device identity for {role}/{ordinal}")
            loaded, *rows = audit_samples(samples_file, report, profile["waves"], devices)
            histories[role][name].append((ordinal, rows))
            records.append({"profile": name, "active_s": report["elapsed_s"],
                            "report_sha256": summary["report_sha256"],
                            "samples_sha256": summary["samples_sha256"],
                            "loaded_gpu_mib": loaded["gpu_mib"], "loaded_rss_kib": loaded["rss_kib"],
                            **memory_window(rows, report["elapsed_s"])})
        active = sum(record["active_s"] for record in records)
        require(math.isclose(active, version["active_s"], rel_tol=1e-12)
                and active >= HOURS[role] * 3600, f"Wrong {role} observed duration")
        observed[role] = {"active_s": active, "sessions": records}

    comparisons = []
    for name, baseline in histories["baseline"].items():
        candidate = histories["candidate"][name]
        require(len(candidate) >= len(baseline), f"Missing candidate rotation for {name}")
        for (old_id, old), (new_id, new) in zip(baseline, candidate):
            horizon = min(old[-1]["active_s"], new[-1]["active_s"])
            require(old[0]["gpu_mib"].keys() == new[0]["gpu_mib"].keys(),
                    f"Cannot compare different physical GPUs for {name}")
            comparisons.append({"profile": name, "horizon_s": horizon,
                                "baseline_ordinal": old_id, "candidate_ordinal": new_id,
                                "baseline": memory_window(old, horizon),
                                "candidate": memory_window(new, horizon)})
    return {"status": "SOAK_MEMORY_OBSERVATIONS_VERIFIED", "plan_sha256": expected_plan_sha256,
            "status_sha256": sha256(status_file), "ops_sha256": plan["ops_sha256"],
            "per_version": observed, "matched_windows": comparisons, "sdk_qualified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-plan", action="store_true")
    args = parser.parse_args()
    if args.check_plan:
        path = args.root / "frozen-plan.json"
        require(sha256(path) == args.plan_sha256, "Frozen soak plan hash mismatch")
        result = {"status": "SOAK_REVIEW_SCHEDULE_VERIFIED", "plan_sha256": args.plan_sha256,
                  "hours": HOURS, "sessions": {role: len(items)
                                               for role, items in schedule(read(path)).items()}}
    else:
        result = review(args.root, args.plan_sha256)
    if args.output:
        write(args.output, result)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
