#!/usr/bin/env python3
"""Grade raw installed-wheel model benchmarks against a predeclared metric family.

Plan v1 contains runner_sha256, artifacts (baseline/candidate, each with
wheel_sha256 and ops_sha256), profiles (protocol_fingerprint and metric names
mapped to stable/cold), and sessions (session name to ABBA block count). A
collection manifest uses the descriptive reader's session records, omitting
the ab field for calibration. All filesystem paths are relative to the
collection manifest. Keep the calibration output hash before collecting A/B.

For a freshly rebuilt wheel, calibrate against the same frozen baseline and
A/A collections with --candidate-wheel, --candidate-build-report,
--candidate-install and --rebound-plan. Use the resulting plan for A/B.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from benchmark_lm import extract_wheel
from compare_lm_performance import METRICS, canonical, compare, digest, read_collection, read_json, require, sha

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conformance.performance import LM_RELEASE_POLICY, MIN_PAIRS, MIN_SESSIONS, assess


OPS = "infinilm/_lib/libinfiniops.so"


def load_plan(plan):
    require(set(plan) == {"schema_version", "runner_sha256", "artifacts", "profiles", "sessions"}
            and type(plan["schema_version"]) is int and plan["schema_version"] == 1,
            "invalid qualification plan")
    sha(plan["runner_sha256"], "runner")
    artifacts = plan["artifacts"]
    require(set(artifacts) == {"baseline", "candidate"}, "both artifacts must be frozen")
    for item in artifacts.values():
        require(set(item) == {"wheel_sha256", "ops_sha256"}, "wheel and Ops hashes required")
        for key, value in item.items():
            sha(value, key)
    require(artifacts["baseline"]["wheel_sha256"] != artifacts["candidate"]["wheel_sha256"],
            "frozen A/B wheels must differ")
    profiles, sessions = plan["profiles"], plan["sessions"]
    require(isinstance(profiles, dict) and profiles, "no profiles")
    require(isinstance(sessions, dict) and len(sessions) >= MIN_SESSIONS
            and all(isinstance(name, str) and name.strip() and "/" not in name and len(name) <= 128
                    and type(count) is int and count > 0 for name, count in sessions.items())
            and sum(sessions.values()) >= MIN_PAIRS, "insufficient frozen ABBA blocks or sessions")
    metrics = {}
    for profile, item in profiles.items():
        require(isinstance(profile, str) and profile.strip() and "/" not in profile and len(profile) <= 128
                and set(item) == {"protocol_fingerprint", "metrics"}, "invalid profile")
        sha(item["protocol_fingerprint"], "profile protocol")
        require(isinstance(item["metrics"], dict) and item["metrics"], "missing mandatory metrics")
        for name, kind in item["metrics"].items():
            require(name in METRICS and kind == ("stable" if name.startswith("stable_") else "cold"),
                    f"invalid metric or measurement class: {name}")
            metrics[f"{profile}/{name}"] = {"direction": "lower", "class": kind}
    return metrics


def installed_candidate_plan(plan, wheel, build_report, installed_root):
    """Bind the new wheel without carrying a calibration or candidate sample over."""
    load_plan(plan)
    report = read_json(build_report)
    require(report.get("status") == "BUILT_AND_IMPORTED" and report.get("lm_built") is True,
            "new wheel lacks a successful unchanged LM build receipt")
    require(report.get("work_sources_after", {}).get("status") == "verified",
            "new wheel lacks source integrity verification")
    require(report.get("native_load", {}).get("sdk_prefix_used_for_loading") is False,
            "new wheel lacks isolated native-load verification")
    wheel_sha256 = digest(wheel)
    require(wheel_sha256 == report["wheel"]["wheel_sha256"], "new wheel differs from its build receipt")
    manifest = extract_wheel({"wheel": wheel, "build_report": build_report,
                              "installed_root": installed_root}, installed_root)
    ops_sha256 = manifest["native_files"][OPS]
    require(report["sdk_before"]["files"]["lib/libinfiniops.so"] == ops_sha256,
            "new wheel Ops differs from the consumed SDK")
    rebound = {**plan, "artifacts": {**plan["artifacts"],
               "candidate": {"wheel_sha256": wheel_sha256, "ops_sha256": ops_sha256}}}
    load_plan(rebound)
    return rebound


def samples_from_collections(plan, manifest, base, phase):
    require(set(manifest) == {"schema_version", "sessions"}
            and type(manifest["schema_version"]) is int and manifest["schema_version"] == 1
            and isinstance(manifest["sessions"], list), "invalid collection manifest")
    pairs = {}
    required = {"profile", "session", "runner", "aa"} | ({"ab"} if phase == "ab" else set())
    for row in manifest["sessions"]:
        require(set(row) == required and all(isinstance(v, str) and v for v in row.values()),
                "invalid collection session")
        key = (row["profile"], row["session"])
        require(key not in pairs, "duplicate profile/session")
        require(digest((base / row["runner"]).resolve()) == plan["runner_sha256"], "runner bytes changed")
        pairs[key] = row
    require(set(pairs) == {(p, s) for p in plan["profiles"] for s in plan["sessions"]},
            "frozen profile/session matrix differs")
    rows = None
    if phase == "ab":
        # The raw reader verifies cross-arm correctness, runtime and calibration,
        # plus the absence of reused worker observations.
        rows = compare(manifest, base)["profiles"]
    result = {kind: {"samples": {}, "report_sha256": {}} for kind in ("aa", "ab")}
    used = set()
    for profile, definition in plan["profiles"].items():
        cohort = None
        for session, blocks in plan["sessions"].items():
            pair = pairs[(profile, session)]
            key = f"{profile}/{session}"
            if rows is None:
                collections = {"aa": read_collection((base / pair["aa"]).resolve(), plan["runner_sha256"])}
            else:
                verified = next(row for row in rows[profile]["sessions"] if row["session"] == session)
                collections = {kind: verified[kind] for kind in ("aa", "ab")}
            for kind, collection in collections.items():
                require(collection["comparison"] == kind and collection["protocol_fingerprint"]
                        == definition["protocol_fingerprint"], "frozen collection role or protocol differs")
                require(collection["device_gate_status"] == "recorded_and_checked",
                        "physical GPU ownership evidence missing")
                require(len(collection["blocks"]) == blocks, "frozen session block count differs")
                for label in ("baseline", "candidate"):
                    artifact = plan["artifacts"]["baseline" if kind == "aa" else label]
                    require(collection["artifact_wheel_sha256"][label] == artifact["wheel_sha256"]
                            and collection["wheel_manifests"][label]["native_files"][OPS] == artifact["ops_sha256"],
                            "runtime artifact differs from frozen wheel/Ops")
                signature = {field: collection[field] for field in
                             ("host", "gpu_identity", "system_runtime_identity", "inputs_guard", "correctness")}
                if cohort is None:
                    cohort = signature
                require(signature == cohort, "profile host, GPU, runtime, inputs or outputs changed")
                evidence = {collection["report_sha256"], collection["config"]["output_root"],
                            *collection["worker_hashes"]}
                require(not used.intersection(evidence), "duplicate collection, output or worker")
                used.update(evidence)
                result[kind]["report_sha256"][key] = collection["report_sha256"]
                for name in definition["metrics"]:
                    target = result[kind]["samples"].setdefault(f"{profile}/{name}", [])
                    for index, block in enumerate(collection["blocks"]):
                        target.append({"run_id": f"{kind}/{session}/{index}", "baseline_session": session,
                                       "candidate_session": session, "baseline": block["baseline_ns"][name],
                                       "candidate": block["candidate_ns"][name]})
    return result


def grade(plan, plan_sha, manifest, base, *, calibration=None):
    metrics = load_plan(plan)
    phase = "ab" if calibration is not None else "aa"
    collections = samples_from_collections(plan, manifest, base, phase)
    baseline = plan["artifacts"]["baseline"]["ops_sha256"] + "/" + plan["artifacts"]["baseline"]["wheel_sha256"]
    candidate = plan["artifacts"]["candidate"]["ops_sha256"] + "/" + plan["artifacts"]["candidate"]["wheel_sha256"]
    report = {"scope": "frozen model API metric family; no service, long-run or platform qualification",
              "plan_sha256": plan_sha, "aa_reports": collections["aa"]["report_sha256"], "policies": {}}
    for name, policy in (("strict", {}), ("lm_2pct_5pct", {"regression_policy": LM_RELEASE_POLICY})):
        protocol = {"protocol_id": plan_sha, "baseline_artifact": baseline, "candidate_artifact": candidate,
                    "metrics": metrics, "log_ratio_model": "independent_normal", "family_confidence": 0.95, **policy}
        report["policies"][name] = assess({
            "schema_version": 1, "phase": "calibrate", "protocol": protocol,
            "baseline_artifact": baseline, "candidate_artifact": baseline,
            "samples": collections["aa"]["samples"],
        })
    report["status"] = ("CALIBRATION_READY" if all(v["status"] == "PASS" for v in report["policies"].values())
                        else "CALIBRATION_INSUFFICIENT")
    if calibration is None:
        return report
    require(calibration == report and report["status"] == "CALIBRATION_READY",
            "A/B must match the saved, successful A/A calibration")
    for name, frozen in report["policies"].items():
        report["policies"][name] = assess({
            "schema_version": 1, "phase": "evaluate", "frozen_protocol": frozen["frozen_protocol"],
            "protocol_fingerprint": frozen["protocol_fingerprint"], "baseline_artifact": baseline,
            "candidate_artifact": candidate, "samples": collections["ab"]["samples"],
        })
    report.update(status="FORMAL_MODEL_METRICS_EVALUATED", ab_reports=collections["ab"]["report_sha256"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--calibration-sha256")
    parser.add_argument("--candidate-wheel", type=Path)
    parser.add_argument("--candidate-build-report", type=Path)
    parser.add_argument("--candidate-install", type=Path)
    parser.add_argument("--rebound-plan", type=Path)
    args = parser.parse_args()
    require(bool(args.calibration) == bool(args.calibration_sha256), "calibration and prior hash must be paired")
    candidate_args = (args.candidate_wheel, args.candidate_build_report,
                      args.candidate_install, args.rebound_plan)
    if any(candidate_args):
        require(all(candidate_args) and not args.calibration,
                "candidate rebinding requires all four arguments and calibration-only inputs")
        require(args.rebound_plan.resolve() != args.output.resolve(),
                "rebound plan and calibration output must be distinct")
        require(not args.rebound_plan.exists() and not args.output.exists(),
                "rebound plan and calibration output must be new files")
    calibration = None
    if args.calibration:
        require(digest(args.calibration) == args.calibration_sha256, "saved calibration hash differs")
        calibration = read_json(args.calibration)
    plan = read_json(args.plan)
    rebound_bytes = None
    plan_sha = digest(args.plan)
    if args.rebound_plan:
        plan = installed_candidate_plan(plan, args.candidate_wheel,
                                        args.candidate_build_report, args.candidate_install)
        rebound_bytes = canonical(plan) + b"\n"
        plan_sha = hashlib.sha256(rebound_bytes).hexdigest()
    report = grade(plan, plan_sha, read_json(args.manifest),
                   args.manifest.resolve().parent, calibration=calibration)
    if rebound_bytes is not None:
        with args.rebound_plan.open("xb") as output:
            output.write(rebound_bytes)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps({"status": report["status"], "policies":
                      {name: value["status"] for name, value in report["policies"].items()}}))
    return int(any(value["status"] != "PASS" for value in report["policies"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
