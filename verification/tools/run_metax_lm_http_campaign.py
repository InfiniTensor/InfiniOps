#!/usr/bin/env python3
"""Collect the frozen MetaX HTTP A/A and, if admitted, the A/B campaign."""

import argparse
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time

TOOLS = Path(__file__).resolve().parent
sys.path[:0] = [str(TOOLS.parent), str(TOOLS)]
from conformance.baseline_build import _run
from conformance.sources import sha256_file, write_json_new
from metax_http_evidence import service_arguments
from qualify_lm_http_performance import ORDER, read, require, validate_plan
from validate_lm_async_service import write


PLAN_JOB_FIELDS = (
    "service", "gpu_identity", "runtime", "reservation", "prompt_tokens", "model_manifest_sha256",
    "model_lock_sha256", "environment_lock_sha256", "workload",
)
REQUIRED_TOOLS = (
    "tools/benchmark_lm_http.py", "tools/qualify_lm_http_performance.py",
    "tools/metax_http_evidence.py", "tools/validate_lm_async_service.py",
    "tools/validate_lm_moe_ep.py", "tools/probe_metax_lm_checkpoint.py",
    "tools/run_metax_lm_http_campaign.py", "conformance/performance.py",
    "conformance/baseline_build.py", "conformance/sources.py", "conformance/io.py",
)


def verify_file(path, expected):
    path = Path(path).resolve(strict=True)
    require(sha256_file(path) == expected, f"Frozen HTTP input changed: {path}")


def verify_tools(plan):
    require(set(plan["tools_sha256"]) == set(REQUIRED_TOOLS), "Incomplete MetaX HTTP tool lock")
    for source in REQUIRED_TOOLS:
        verify_file(TOOLS.parent / source, plan["tools_sha256"][source])


def verify_campaign(args):
    verify_file(args.plan, args.plan_sha256)
    plan = read(args.plan)
    require(plan["platform"] == "metax", "This controller requires a MetaX HTTP plan")
    request_cases = validate_plan(plan)
    verify_tools(plan)
    reservation = plan["reservation"]
    require(reservation["scope"] == "exclusive_device_window"
            and reservation["device"] == plan["gpu_identity"]
            and reservation["start_unix_ns"] < reservation["end_unix_ns"],
            "Expected a frozen exclusive window for this MetaX device")
    verify_file(reservation["evidence_path"], reservation["evidence_sha256"])
    jobs = {}
    for role, path in (("baseline", args.baseline_job), ("candidate", args.candidate_job)):
        verify_file(path, plan["job_templates_sha256"][role])
        job = read(path)
        artifact = plan["artifacts"][role]
        require(job["platform"] == "metax" and job["preflight"] is False
                and all(job[field] == plan[field] for field in PLAN_JOB_FIELDS)
                and job["overlay"]["sha256"] == plan["overlay_sha256"],
                "MetaX HTTP job differs from the campaign plan")
        service_arguments(job)
        require(job["wheel_sha256"] == artifact["wheel_sha256"]
                and job["manifest"]["pip_installed"] is True
                and job["manifest"]["native_files"]["infinilm/_lib/libinfiniops.so"] == artifact["ops_sha256"],
                f"Wrong MetaX HTTP artifact for {role}")
        for file, sha in (
            (job["wheel"], artifact["wheel_sha256"]), (job["overlay"]["lock"], plan["overlay_sha256"]),
            (job["model_lock"], plan["model_lock_sha256"]),
            (job["runtime"]["environment_lock"], plan["environment_lock_sha256"]),
            (job["runner"], plan["benchmark_sha256"]),
        ):
            verify_file(file, sha)
        jobs[role] = job
    require(jobs["baseline"]["wheel_sha256"] != jobs["candidate"]["wheel_sha256"]
            and plan["artifacts"]["baseline"]["ops_sha256"] != plan["artifacts"]["candidate"]["ops_sha256"],
            "Expected separate old and candidate MetaX packages")
    cpus = plan["runtime"]["cpu_affinity"]
    require(cpus and all(type(cpu) is int and cpu >= 0 for cpu in cpus)
            and list(sorted(set(cpus))) == cpus, "Invalid frozen CPU affinity")
    return plan, jobs, 2 * len(request_cases) * sum(plan["sessions"].values())


def run_process(argv, log, timeout):
    return _run([str(value) for value in argv], cwd=log.parent, env=os.environ.copy(),
                log_path=log, timeout=timeout)["returncode"]


def collect(args, plan, jobs):
    runner = TOOLS / "benchmark_lm_http.py"
    grader = TOOLS / "qualify_lm_http_performance.py"
    state = {"plan_sha256": args.plan_sha256, "aa_workers": 0, "ab_workers": 0}
    calibration_path = args.output / "aa-qualification.json"
    calibration_sha = None
    affinity = ",".join(str(cpu) for cpu in plan["runtime"]["cpu_affinity"])
    for phase in ("aa", "ab"):
        verify_file(args.plan, args.plan_sha256)
        verify_tools(plan)
        for session, blocks in plan["sessions"].items():
            for block in range(blocks):
                for position, label in enumerate(ORDER):
                    role = "baseline" if phase == "aa" else label
                    if role == "candidate":
                        require(calibration_sha is not None, "A/B has no sealed A/A calibration")
                        verify_file(calibration_path, calibration_sha)
                    verify_file(runner, plan["tools_sha256"]["tools/benchmark_lm_http.py"])
                    target = args.output / phase / session / f"block-{block:03d}" / f"{position}-{label}"
                    target.mkdir(parents=True)
                    job = target / "job.json"
                    write_json_new(job, {**jobs[role], "measurement_kind": "formal",
                                         "plan_sha256": args.plan_sha256, "formal_run": {
                                             "phase": phase, "session": session, "block": block,
                                             "position": position,
                                         }})
                    status = {"status": f"COLLECTING_{phase.upper()}", **state,
                              "session": session, "block": block, "position": position}
                    write(args.output / "progress.json", status)
                    result = run_process(
                        ["/usr/bin/taskset", "-c", affinity, jobs[role]["python"], "-I", "-B", runner, "--job", job],
                        target / "controller.log", 5400,
                    )
                    require(result == 0 and read(target / "report.json")["status"] == "HTTP_REQUESTS_RECORDED",
                            f"MetaX HTTP worker failed: {target}")
                    state[f"{phase}_workers"] += 1
        verify_file(args.plan, args.plan_sha256)
        verify_tools(plan)
        output = args.output / f"{phase}-qualification.json"
        command = [sys.executable, "-I", "-B", grader, "--plan", args.plan, "--runs", args.output, "--output", output]
        if phase == "ab":
            verify_file(calibration_path, calibration_sha)
            command += ["--calibration", calibration_path, "--calibration-sha256", calibration_sha]
        code = run_process(command, args.output / f"{phase}-qualification.log", 3600)
        result = read(output)
        if phase == "aa":
            calibration_sha = sha256_file(calibration_path)
            state["calibration_sha256"] = calibration_sha
            write_json_new(args.output / "calibration-seal.json", {
                "plan_sha256": args.plan_sha256, "calibration_sha256": calibration_sha, "status": result["status"],
            })
            if code or result["status"] != "HTTP_CALIBRATION_READY":
                write(args.output / "progress.json", {"status": result["status"], **state})
                return 1
        else:
            write(args.output / "progress.json", {"status": result["status"], **state,
                                                 "assessment_sha256": sha256_file(output)})
            return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--baseline-job", type=Path, required=True)
    parser.add_argument("--candidate-job", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    try:
        args.plan = args.plan.resolve(strict=True)
        plan, jobs, requests = verify_campaign(args)
        if args.verify_only:
            print(json.dumps({"status": "METAX_HTTP_PLAN_VERIFIED", "requests_per_arm": requests,
                              "plan_sha256": args.plan_sha256, "device_started": False}))
            return 0
        require(sys.platform == "linux" and args.output is not None and args.lock is not None,
                "Collection needs Linux, a new output directory and the task device lock")
        require(plan["reservation"]["start_unix_ns"] <= time.time_ns() <= plan["reservation"]["end_unix_ns"],
                "Current time is outside the exclusive device window")
        import fcntl

        args.output = Path(os.path.abspath(args.output))
        lock_fd = os.open(args.lock, os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, 0o644)
        with os.fdopen(lock_fd) as lock:
            require(stat.S_ISREG(os.fstat(lock.fileno()).st_mode), "Expected a regular task device lock")
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            args.output.mkdir()
            write_json_new(args.output / "campaign-start.json", {
                "plan_sha256": args.plan_sha256, "requests_per_arm_and_phase": requests,
                "reservation": plan["reservation"],
            })
            try:
                return collect(args, plan, jobs)
            except (KeyError, TypeError, ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as error:
                previous = args.output / "progress.json"
                state = read(previous) if previous.exists() else {}
                write(previous, {**state, "status": "FAILED", "error": str(error)})
                raise
    except (KeyError, TypeError, ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"MetaX HTTP campaign stopped: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
