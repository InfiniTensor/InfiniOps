#!/usr/bin/env python3
"""Recompute service metrics from raw HTTP evidence and evaluate frozen paired runs."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys

VERIFICATION = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(VERIFICATION), str(VERIFICATION / "tools")]
from conformance.performance import LM_RELEASE_POLICY, MIN_PAIRS, MIN_SESSIONS, assess


ORDER = ("baseline", "candidate", "candidate", "baseline")
MIN_REQUESTS = 10000
METRICS = {
    **{f"{name}_p{percent}": {"direction": "lower", "class": "tail" if percent == 99 else "stable"}
       for name in ("first_content_ns", "request_ns") for percent in (50, 95, 99)},
    "requests_per_second": {"direction": "higher", "class": "stable"},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values, percent):
    return sorted(values)[(len(values) * percent + 99) // 100 - 1]


def aggregate(processes):
    require(len(processes) == 2, "Each arm requires two fresh process measurements")
    rows = processes[0]["samples"] + processes[1]["samples"]
    elapsed = sum(proc["elapsed_ns"] for proc in processes)
    return {
        **{f"{name}_p{percent}": percentile([row[name] for row in rows], percent)
           for name in ("first_content_ns", "request_ns") for percent in (50, 95, 99)},
        "requests_per_second": len(rows) * 1e9 / elapsed,
    }


def validate_plan(plan):
    require(plan["schema_version"] == 1 and plan["metrics"] == METRICS, "Invalid metric family")
    require(plan.get("platform", "cuda") in ("cuda", "metax"), "Unknown HTTP performance platform")
    sessions = plan["sessions"]
    require(len(sessions) >= MIN_SESSIONS and all(type(x) is int and x > 0 for x in sessions.values())
            and sum(sessions.values()) >= MIN_PAIRS, "Not enough planned blocks or sessions")
    require(all(name.startswith("session-") and name.removeprefix("session-").isdigit() for name in sessions),
            "Invalid session identifiers")
    workload = plan["workload"]
    cases = [row["id"] for row in workload["cases"]]
    require(cases and len(set(cases)) == len(cases) and workload["measured_waves"] > 0,
            "Invalid workload")
    scheduled = len(cases) * workload["measured_waves"] * sum(sessions.values()) * 2
    require(scheduled >= MIN_REQUESTS, "Fewer than 10,000 planned requests per arm")
    return cases * workload["measured_waves"]


def validate_metax_observations(result, device):
    from metax_http_evidence import validate_device_report

    snapshots = result["idle_observations"]
    owners = result["device_observations"]
    require([row["phase"] for row in snapshots] == ["admission-first", "admission-second", "released"]
            and [row["phase"] for row in owners] == ["before_http_requests", "after_http_requests"],
            "MetaX device isolation snapshots differ")
    chronological = snapshots[:2] + owners + snapshots[2:]
    pid = result["identity"]["pid"]
    expected_pids = (None, None, pid, pid, None)
    ticks = []
    query = None
    for row, owner in zip(chronological, expected_pids):
        require(row["status"] == "OBSERVED" and row["identity"] == device
                and row["allowed_pid"] == owner and len(row["commands"]) == 1,
                "MetaX device isolation snapshots differ")
        command = row["commands"][0]
        argv = command["argv"]
        require(len(argv) == 3 and PurePosixPath(argv[0]).is_absolute()
                and argv[1:] == ["-i", str(device["index"])] and query in (None, argv),
                "MetaX device query differs between snapshots")
        query = argv
        try:
            validate_device_report(command["stdout"], device, owner)
        except RuntimeError as error:
            raise ValueError(f"Invalid raw MetaX device report for {row['phase']}: {error}") from error
        tick = command["started_unix_ns"]
        require(type(tick) is int, "Invalid MetaX device observation timestamp")
        ticks.append(tick)
    require(all(before < after for before, after in zip(ticks, ticks[1:])),
            "MetaX device observations are out of order")
    return ticks


def validate_platform_capture(plan, job, result, artifact):
    platform = plan.get("platform", "cuda")
    require(job.get("platform", "cuda") == platform, "Collection platform differs from plan")
    if platform == "cuda":
        return

    from metax_http_evidence import EAGER_REPORT

    require(job["measurement_kind"] == result["measurement_kind"] == "formal"
            and all(job[key] == plan[key] for key in (
                "service", "gpu_identity", "runtime", "reservation", "prompt_tokens", "model_manifest_sha256",
            )), "MetaX runtime, service or reservation differs from plan")
    require(result["nonstreaming"]["prompt_tokens"] == plan["prompt_tokens"]
            and len(result["listeners"]) == 1 and result["listeners"][0].startswith("0100007F:")
            and result["execution_witness"] == {"method_restored": True, "native_reports": [EAGER_REPORT] * 2},
            "MetaX loopback address, workload or native eager witness differs")
    expected = {
        "infinilm/_lib/libinfinirt.so": plan["shared_rt_sha256"],
        "infinilm/_lib/libinfiniccl.so": plan["shared_ccl_sha256"],
        "infinilm/_lib/libinfinilm_runtime.so": artifact["lm_runtime_sha256"],
    }
    native = result["identity"]["native"]["project"]
    require(all(native[name]["sha256"] == sha for name, sha in expected.items()),
            "MetaX RT, CCL or LM runtime differs from plan")
    ticks = validate_metax_observations(result, plan["gpu_identity"])
    reservation = plan["reservation"]
    require(reservation["scope"] == "exclusive_device_window" and reservation["device"] == plan["gpu_identity"]
            and reservation["start_unix_ns"] <= ticks[0] and ticks[-1] <= reservation["end_unix_ns"],
            "MetaX device observations fall outside the locked exclusive window")


def collect_phase(plan, plan_hash, root, phase, used, cohort):
    expected = validate_plan(plan)
    samples = {name: [] for name in METRICS}
    reports, requests = {}, {"baseline": 0, "candidate": 0}
    for session, count in plan["sessions"].items():
        for block in range(count):
            arms = {"baseline": [], "candidate": []}
            for position, label in enumerate(ORDER):
                relative = f"{phase}/{session}/block-{block:03d}/{position}-{label}"
                location = root / relative
                config_file, report_file = location / "job.json", location / "report.json"
                job, result = read(config_file), read(report_file)
                require(job["formal_run"] == {"phase": phase, "session": session, "block": block, "position": position}
                        and job["plan_sha256"] == plan_hash and job["workload"] == plan["workload"]
                        and job["model_lock_sha256"] == plan["model_lock_sha256"]
                        and job["overlay"]["sha256"] == plan["overlay_sha256"]
                        and job["environment_lock_sha256"] == plan["environment_lock_sha256"]
                        and not job["preflight"], "Collection job differs from frozen plan")
                require(result["status"] == "HTTP_REQUESTS_RECORDED"
                        and result["case_sha256"] == digest(config_file), "Worker did not measure the planned run")
                artifact = plan["artifacts"]["baseline" if phase == "aa" else label]
                identity = result["identity"]
                require(job["manifest"]["pip_installed"] is True
                        and job["wheel_sha256"] == artifact["wheel_sha256"]
                        and job["manifest"]["native_files"]["infinilm/_lib/libinfiniops.so"] == artifact["ops_sha256"]
                        and identity["native"]["project"]["infinilm/_lib/libinfiniops.so"]["sha256"] == artifact["ops_sha256"]
                        and identity["overlay_sha256"] == plan["overlay_sha256"], "Wrong runtime artifact")
                process = (identity["linux_boot_id"], identity["pid"], identity["start_ticks"])
                require(process not in used, "Reused server process observation")
                used.add(process)
                devices = result["device_observations"]
                require(len(devices) == 2 and all(
                    d["status"] == "OBSERVED" and d["identity"] == job["gpu_identity"]
                    and d["allowed_pid"] == identity["pid"] for d in devices
                ), "GPU ownership evidence missing")
                validate_platform_capture(plan, job, result, artifact)
                rows = result["samples"]
                require([row["case"] for row in rows] == expected and type(result["elapsed_ns"]) is int
                        and result["elapsed_ns"] > 0, "Requested service mix or count differs")
                for row in rows:
                    a, b = row["first_content_ns"], row["request_ns"]
                    require(type(a) is int and type(b) is int and 0 < a <= b <= result["elapsed_ns"]
                            and row["finish"] == "length" and len(row["sha256"]) == 64, "Invalid latency evidence")
                signature = {
                    "outputs": [row["sha256"] for row in rows], "routes": result["routes"],
                    "nonstreaming": result["nonstreaming"], "nonstreaming_sha256": result["nonstreaming_sha256"],
                    "gpu_identity": job["gpu_identity"],
                    "system_runtime": identity["native"]["system_runtime_identity"],
                }
                if not cohort:
                    cohort.update(signature)
                require(cohort == signature, "Outputs, runtime or physical GPU changed")
                arms[label].append(result)
                requests[label] += len(rows)
                reports[relative] = digest(report_file)
            old, new = aggregate(arms["baseline"]), aggregate(arms["candidate"])
            for name in samples:
                samples[name].append({
                    "run_id": f"{phase}/{session}/{block}", "baseline_session": session, "candidate_session": session,
                    "baseline": old[name], "candidate": new[name],
                })
    require(all(n >= MIN_REQUESTS for n in requests.values()), "Insufficient completed HTTP requests")
    return {"samples": samples, "report_sha256": reports, "requests_per_arm": requests}


def grade(plan, plan_hash, root, previous=None):
    used, cohort = set(), {}
    aa = collect_phase(plan, plan_hash, root, "aa", used, cohort)
    ids = {role: a["ops_sha256"] + "/" + a["wheel_sha256"] for role, a in plan["artifacts"].items()}
    result = {"scope": plan["scope"], "plan_sha256": plan_hash, "aa_reports": aa["report_sha256"],
              "aa_requests_per_arm": aa["requests_per_arm"], "policies": {}}
    for name, extra in (("strict", {}), ("lm_2pct_5pct", {"regression_policy": LM_RELEASE_POLICY})):
        protocol = {"protocol_id": plan_hash, "baseline_artifact": ids["baseline"],
                    "candidate_artifact": ids["candidate"], "metrics": METRICS,
                    "log_ratio_model": "independent_normal", "family_confidence": 0.95, **extra}
        result["policies"][name] = assess({
            "schema_version": 1, "phase": "calibrate", "protocol": protocol,
            "baseline_artifact": ids["baseline"], "candidate_artifact": ids["baseline"], "samples": aa["samples"],
        })
    ready = all(p["status"] == "PASS" for p in result["policies"].values())
    result["status"] = "HTTP_CALIBRATION_READY" if ready else "HTTP_CALIBRATION_INSUFFICIENT"
    if previous is None:
        return result
    require(ready and previous == result, "A/B requires the unchanged successful precommitted calibration")
    ab = collect_phase(plan, plan_hash, root, "ab", used, cohort)
    for name, phase in result["policies"].items():
        result["policies"][name] = assess({
            "schema_version": 1, "phase": "evaluate", "frozen_protocol": phase["frozen_protocol"],
            "protocol_fingerprint": phase["protocol_fingerprint"], **{f"{k}_artifact": v for k, v in ids.items()},
            "samples": ab["samples"],
        })
    result.update(status="HTTP_PERFORMANCE_EVALUATED", ab_reports=ab["report_sha256"],
                  ab_requests_per_arm=ab["requests_per_arm"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--calibration-sha256")
    args = parser.parse_args()
    require(bool(args.calibration) == bool(args.calibration_sha256), "Calibration and SHA-256 must be paired")
    prior = None
    if args.calibration:
        require(digest(args.calibration) == args.calibration_sha256, "Calibration was changed after A/A")
        prior = read(args.calibration)
    result = grade(read(args.plan), digest(args.plan), args.runs, prior)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
    return int(any(p["status"] != "PASS" for p in result["policies"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
