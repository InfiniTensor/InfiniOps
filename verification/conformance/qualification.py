"""Fail-closed qualification summary bound to a frozen case manifest."""

import hashlib
import json
import re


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


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def qualify(manifest, evidence, expected_manifest_fingerprint):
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
    for field in (
        "source_stack_fingerprint",
        "baseline_artifact_sha256",
        "candidate_artifact_sha256",
    ):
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
        indexed[key] = row
    incomplete, failed = [], []
    for gate, cases in required.items():
        for case in cases:
            row = indexed.get((gate, case), {})
            if row.get("status") == "FAIL":
                failed.append({"gate": gate, "case": case})
            elif row.get("status") != "PASS":
                incomplete.append({"gate": gate, "case": case})
    return {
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
