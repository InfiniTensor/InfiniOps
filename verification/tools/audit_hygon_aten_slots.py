#!/usr/bin/env python3
"""Audit three frozen Hygon ATen slots from installed SDK query evidence."""

import argparse
import json
from pathlib import Path, PurePosixPath
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conformance.sources import sha256_file


ATEN_SLOTS = {"add": 1, "gemm": 2, "rotary_embedding": 1}


def read_arm(report, role, ops_sha256, rt_sha256):
    arm = report["artifacts"][role]
    mappings = arm["sdk_libraries"]
    expected = {"libinfiniops.so": ops_sha256, "libinfinirt.so": rt_sha256}
    if any(not PurePosixPath(path).is_absolute() for path in mappings):
        raise ValueError(f"{role} has relative loader evidence")
    if len(mappings) != len(expected) or {
        PurePosixPath(path).name: digest for path, digest in mappings.items()
    } != expected:
        raise ValueError(f"{role} did not load the intended Ops and shared fixed RT")

    result = {}
    for operator, slot in ATEN_SLOTS.items():
        row = arm["observed"][f"hygon/{operator}"]
        active, default = row["active"], row["default"]
        if (not isinstance(active, list) or any(type(value) is not int for value in active)
                or len(active) != len(set(active)) or not set(active) <= {0, slot}
                or 0 not in active or type(default) is not int or default not in active):
            raise ValueError(f"{role} {operator} has an invalid Hygon slot observation")
        result[operator] = {"active": active, "default": default}
    return result


def classify_change(old, new, slot):
    enabled_before, enabled_after = slot in old["active"], slot in new["active"]
    if enabled_before != enabled_after:
        return "MISSING_LEGACY_ALTERNATE" if enabled_before else "UNEXPECTED_ALTERNATE"
    if old["default"] != new["default"]:
        return "DEFAULT_SLOT_CHANGED"
    if old["active"] != new["active"]:
        return "ACTIVE_SLOT_ORDER_CHANGED"
    return "ALTERNATE_PRESERVED" if enabled_before else "ALTERNATE_STILL_UNAVAILABLE"


def audit(report, baseline_sha256, candidate_sha256, rt_sha256):
    if (report["gpu_executed"] is not False or "hygon" not in report["devices"]
            or report["status"] not in {"LEGACY_DISPATCH_QUERIES_MATCH", "LEGACY_DISPATCH_QUERIES_DIFFER"}):
        raise ValueError("Expected installed Hygon metadata observations")
    baseline = read_arm(report, "baseline", baseline_sha256, rt_sha256)
    candidate = read_arm(report, "candidate", candidate_sha256, rt_sha256)
    routes = {}
    for operator, slot in ATEN_SLOTS.items():
        old, new = baseline[operator], candidate[operator]
        routes[operator] = {"optional_slot": slot, "baseline": old, "candidate": new,
                            "status": classify_change(old, new, slot)}
    matched = all(item["baseline"] == item["candidate"] for item in routes.values())
    return {
        "status": "HYGON_ATEN_AVAILABILITY_MATCH" if matched else "HYGON_ATEN_AVAILABILITY_DIFFERS",
        "scope": "Installed Hygon slots and legacy defaults for Add, Gemm and RotaryEmbedding",
        "routes": routes,
        "baseline_ops_sha256": baseline_sha256,
        "candidate_ops_sha256": candidate_sha256,
        "shared_rt_sha256": rt_sha256,
        "gpu_executed": False,
        "aten_runtime_qualified": False,
    }


def sha256(value):
    if not re.fullmatch(r"[a-f0-9]{64}", value):
        raise argparse.ArgumentTypeError("Expected a lowercase SHA-256")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-report", required=True, type=Path)
    parser.add_argument("--baseline-ops-sha256", required=True, type=sha256)
    parser.add_argument("--candidate-ops-sha256", required=True, type=sha256)
    parser.add_argument("--rt-sha256", required=True, type=sha256)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        report_digest = sha256_file(args.compare_report)
        report = json.loads(args.compare_report.read_bytes())
        if sha256_file(args.compare_report) != report_digest:
            raise ValueError("Input query evidence changed during the audit")
        result = audit(report, args.baseline_ops_sha256, args.candidate_ops_sha256, args.rt_sha256)
        result["compare_report_sha256"] = report_digest
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2
    return int(result["status"] != "HYGON_ATEN_AVAILABILITY_MATCH")


if __name__ == "__main__":
    raise SystemExit(main())
