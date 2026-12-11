"""Fail-closed qualification summary bound to a frozen case manifest."""

import hashlib
import json
import re

from .io import parse_json
from .sources import _no_symlink, _safe_relative, sha256_file


GATES = (
    "installed-consumption",
    "operator-correctness",
    "model-correctness",
    "state-and-concurrency",
    "performance",
    "baseline-soak",
    "candidate-soak",
    "recovery",
)

IDENTITY_FIELDS = (
    "source_stack_fingerprint",
    "baseline_artifact_sha256",
    "candidate_artifact_sha256",
)


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _report_file(root, relative):
    path = _no_symlink(root / _safe_relative(relative))
    if not path.is_file():
        raise ValueError(f"Missing qualification report: {relative}")
    return path


def _verify_case_report(root, row, binding):
    path = _report_file(root, row.get("report_path"))
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row.get("report_sha256"):
        raise ValueError(f"Case report hash mismatch: {row['report_path']}")
    report = parse_json(raw.decode("utf-8"))
    expected = {**binding, **{key: row[key] for key in ("gate", "case", "status")}}
    if not isinstance(report, dict) or any(
        report.get(key) != value for key, value in expected.items()
    ):
        raise ValueError(f"Case report binding mismatch: {row['report_path']}")
    inputs = report.get("input_reports")
    if not isinstance(inputs, list) or not inputs:
        raise ValueError(f"Case report requires input reports: {row['report_path']}")
    seen = {path}
    for entry in inputs:
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256"}:
            raise ValueError("Invalid case report input")
        source = _report_file(root, entry["path"])
        if source in seen or sha256_file(source) != entry["sha256"]:
            raise ValueError(f"Duplicate or mismatched input report: {entry['path']}")
        seen.add(source)


def qualify(manifest, evidence, expected_manifest_fingerprint, *, reports_root=None):
    if not isinstance(manifest, dict) or not isinstance(evidence, dict):
        raise ValueError("Qualification inputs must be JSON objects")
    if (
        type(manifest.get("schema_version")) is not int
        or type(evidence.get("schema_version")) is not int
        or manifest.get("schema_version") != 1
        or evidence.get("schema_version") != 1
    ):
        raise ValueError("Unsupported qualification schema")
    expected = fingerprint(manifest)
    if expected != expected_manifest_fingerprint:
        raise ValueError(
            "Manifest differs from the independently frozen approval record"
        )
    if evidence.get("manifest_fingerprint") != expected:
        raise ValueError(
            "Evidence does not reference the frozen qualification manifest"
        )
    for field in IDENTITY_FIELDS:
        value = manifest.get(field, "")
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError(f"Missing content fingerprint: {field}")
        if evidence.get(field) != value:
            raise ValueError(f"Artifact identity mismatch: {field}")
    if manifest["baseline_artifact_sha256"] == manifest["candidate_artifact_sha256"]:
        raise ValueError("A candidate must not be the baseline artifact")
    required = manifest.get("required_cases")
    if not isinstance(required, dict) or set(required) != set(GATES):
        raise ValueError("All qualification gates must have explicit required cases")
    for gate, cases in required.items():
        if (
            not isinstance(cases, list)
            or not cases
            or any(not isinstance(c, str) or not c for c in cases)
            or len(cases) != len(set(cases))
        ):
            raise ValueError(f"Invalid or empty case list: {gate}")
    results = evidence.get("results", [])
    if not isinstance(results, list):
        raise ValueError("Results must be a list")
    indexed = {}
    if reports_root is not None:
        reports_root = _no_symlink(reports_root)
        if not reports_root.is_dir():
            raise ValueError("Qualification reports root must be a directory")
    binding = {field: manifest[field] for field in IDENTITY_FIELDS}
    binding["manifest_fingerprint"] = expected
    verified_reports = 0
    for row in results:
        if not isinstance(row, dict):
            raise ValueError("Qualification result must be an object")
        key = (row.get("gate"), row.get("case"))
        if key in indexed:
            raise ValueError("Duplicate qualification evidence")
        if key[0] not in required or key[1] not in required[key[0]]:
            raise ValueError("Evidence includes a case outside the frozen manifest")
        if row.get("status") not in ("PASS", "FAIL", "INCONCLUSIVE", "NOT_RUN"):
            raise ValueError("Invalid result status")
        if row.get("status") == "PASS":
            if not re.fullmatch(r"[0-9a-f]{64}", str(row.get("report_sha256", ""))):
                raise ValueError(
                    "Passing evidence requires a report content fingerprint"
                )
        if reports_root is not None and row["status"] != "NOT_RUN":
            _verify_case_report(reports_root, row, binding)
            verified_reports += 1
        indexed[key] = row
    incomplete, failed = [], []
    for gate, cases in required.items():
        for case in cases:
            row = indexed.get((gate, case), {})
            if row.get("status") == "FAIL":
                failed.append({"gate": gate, "case": case})
            elif row.get("status") != "PASS":
                incomplete.append({"gate": gate, "case": case})
    summary = {
        "schema_version": 1,
        "kind": "qualification-summary",
        "manifest_fingerprint": expected,
        "status": "FAIL"
        if failed
        else "INCOMPLETE"
        if incomplete
        else "RECORDS_COMPLETE",
        "sdk_qualified": False,
        "failed": failed,
        "incomplete": incomplete,
        "note": "Summary validates submitted records; referenced reports and their provenance require independent audit.",
    }
    if reports_root is not None:
        summary["verified_case_reports"] = verified_reports
        summary["note"] = "Case bindings and input report bytes verified. Collection and execution provenance require independent audit."
    return summary
