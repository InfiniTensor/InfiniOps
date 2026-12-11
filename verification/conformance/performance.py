"""Frozen A/A calibration and paired A/B performance review (standard library).

The Student-t intervals are conditional on independent, normally distributed
per-run log ratios. A sample count does not establish those assumptions. This
module validates evidence structure, not physical artifact identity or hardware.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter


METHOD = "paired-log-mean-student-t-bonferroni-v1"
CONFIDENCE = 0.95
MIN_PAIRS = 30
MIN_SESSIONS = 3
CAPS = {"stable": 0.01, "cold": 0.02, "tail": 0.02}
LM_RELEASE_POLICY = "lm-2pct-target-5pct-ceiling-v1"


class EvidenceError(ValueError):
    """Malformed, inconsistent, or unfrozen evidence."""


def _keys(value, required, where):
    if not isinstance(value, dict) or set(value) != set(required):
        raise EvidenceError(f"{where}: expected exactly {sorted(required)}")


def _identifier(value, where):
    if not isinstance(value, str) or not value.strip() or len(value) > 256:
        raise EvidenceError(f"{where}: expected a nonempty identifier <= 256 chars")
    return value


def _number(value, where):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvidenceError(f"{where}: expected a finite positive number")
    try:
        valid = math.isfinite(value) and value > 0
    except OverflowError:
        valid = False
    if not valid:
        raise EvidenceError(f"{where}: expected a finite positive number")
    return value


def _schema(document):
    if (
        type(document.get("schema_version")) is not int
        or document["schema_version"] != 1
    ):
        raise EvidenceError("schema_version must be integer 1")


def _fingerprint(value):
    try:
        raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise EvidenceError("evidence must be finite JSON data") from exc
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _beta_fraction(a, b, x):
    """Continued fraction for regularized incomplete beta; modified Lentz."""
    floor = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) >= floor else floor)
    result = d
    for m in range(1, 10001):
        m2 = 2 * m
        for coefficient in (
            m * (b - m) * x / ((qam + m2) * (a + m2)),
            -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2)),
        ):
            d = 1.0 + coefficient * d
            d = d if abs(d) >= floor else floor
            c = 1.0 + coefficient / c
            c = c if abs(c) >= floor else floor
            d = 1.0 / d
            delta = d * c
            result *= delta
        if abs(delta - 1.0) <= 3e-14:
            return result
    raise EvidenceError("Student-t numerical calculation did not converge")


def _regularized_beta(x, a, b):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    factor = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return factor * _beta_fraction(a, b, x) / a
    return 1.0 - factor * _beta_fraction(b, a, 1.0 - x) / b


def _t_critical(degrees, tail_probability):
    """Positive t quantile with the given one-sided tail probability."""

    def tail(value):
        return 0.5 * _regularized_beta(
            degrees / (degrees + value * value), degrees / 2.0, 0.5
        )

    low, high = 0.0, 1.0
    while tail(high) > tail_probability:
        high *= 2.0
        if high > 1e12:
            raise EvidenceError("Student-t quantile out of numerical range")
    for _ in range(100):
        middle = (low + high) / 2.0
        if tail(middle) > tail_probability:
            low = middle
        else:
            high = middle
    return high


def _protocol(protocol):
    policy_fields = (
        {"regression_policy"}
        if isinstance(protocol, dict) and "regression_policy" in protocol
        else set()
    )
    _keys(
        protocol,
        {
            "protocol_id",
            "baseline_artifact",
            "candidate_artifact",
            "metrics",
            "log_ratio_model",
            "family_confidence",
        } | policy_fields,
        "protocol",
    )
    if policy_fields and protocol["regression_policy"] != LM_RELEASE_POLICY:
        raise EvidenceError("unknown regression policy")
    for key in ("protocol_id", "baseline_artifact", "candidate_artifact"):
        _identifier(protocol[key], f"protocol.{key}")
    if protocol["baseline_artifact"] == protocol["candidate_artifact"]:
        raise EvidenceError("planned A/B artifact IDs must differ")
    if protocol["log_ratio_model"] != "independent_normal":
        raise EvidenceError("explicit independent_normal log-ratio model is required")
    if protocol["family_confidence"] != CONFIDENCE:
        raise EvidenceError("family_confidence must be 0.95")
    metrics = protocol["metrics"]
    if not isinstance(metrics, dict) or not 1 <= len(metrics) <= 4096:
        raise EvidenceError("protocol.metrics requires 1..4096 mandatory metrics")
    for name, metric in metrics.items():
        _identifier(name, "metric name")
        _keys(metric, {"direction", "class"}, f"metric {name}")
        if metric["direction"] not in ("lower", "higher"):
            raise EvidenceError(f"metric {name}: invalid direction")
        if metric["class"] not in CAPS:
            raise EvidenceError(f"metric {name}: invalid class")
    return metrics


def _samples(samples, metrics):
    _keys(samples, metrics, "samples")
    reference_manifest = None
    for name, runs in samples.items():
        if not isinstance(runs, list) or len(runs) < MIN_PAIRS:
            raise EvidenceError(f"{name}: at least {MIN_PAIRS} paired runs required")
        manifest = {}
        for run in runs:
            _keys(
                run,
                {
                    "run_id",
                    "baseline",
                    "candidate",
                    "baseline_session",
                    "candidate_session",
                },
                f"{name} run",
            )
            run_id = _identifier(run["run_id"], "run_id")
            if run_id in manifest:
                raise EvidenceError(f"{name}: duplicate run_id {run_id}")
            session = _identifier(run["baseline_session"], "baseline_session")
            _identifier(run["candidate_session"], "candidate_session")
            if session != run["candidate_session"]:
                raise EvidenceError(f"{name}/{run_id}: paired sessions differ")
            manifest[run_id] = session
            _number(run["baseline"], f"{name}/{run_id} baseline")
            _number(run["candidate"], f"{name}/{run_id} candidate")
        if len(set(manifest.values())) < MIN_SESSIONS:
            raise EvidenceError(f"{name}: at least {MIN_SESSIONS} sessions required")
        if reference_manifest is not None and manifest != reference_manifest:
            raise EvidenceError(
                "metric family must have identical run/session manifests"
            )
        reference_manifest = manifest
    return reference_manifest


def _intervals(samples, metrics):
    results = {}
    family_size = len(metrics)
    criticals = {}
    for name, metric in metrics.items():
        runs = samples[name]
        signs = 1 if metric["direction"] == "lower" else -1
        values = [
            signs * (math.log(run["candidate"]) - math.log(run["baseline"]))
            for run in runs
        ]
        count = len(values)
        if count not in criticals:
            criticals[count] = _t_critical(
                count - 1, (1 - CONFIDENCE) / (2 * family_size)
            )
        mean = statistics.fmean(values)
        half_width = criticals[count] * statistics.stdev(values) / math.sqrt(count)
        results[name] = {
            "pairs": count,
            "sessions": len({run["baseline_session"] for run in runs}),
            "mean_log_regression": mean,
            "ci_log_lower": mean - half_width,
            "ci_log_upper": mean + half_width,
            "critical_t": criticals[count],
        }
    return results


def _calibrate(document):
    _keys(
        document,
        {
            "schema_version",
            "phase",
            "protocol",
            "baseline_artifact",
            "candidate_artifact",
            "samples",
        },
        "calibration document",
    )
    _schema(document)
    if document["phase"] != "calibrate":
        raise EvidenceError("calibration phase must be calibrate")
    protocol = document["protocol"]
    metrics = _protocol(protocol)
    if not (
        document["baseline_artifact"]
        == document["candidate_artifact"]
        == protocol["baseline_artifact"]
    ):
        raise EvidenceError("A/A requires the frozen baseline artifact on both arms")
    _samples(document["samples"], metrics)
    intervals = _intervals(document["samples"], metrics)
    frozen_metrics = {}
    reasons = []
    for name, result in intervals.items():
        lower, upper = result["ci_log_lower"], result["ci_log_upper"]
        bound = max(abs(lower), abs(upper))
        cap = CAPS[metrics[name]["class"]]
        if lower > 0 or upper < 0:
            reasons.append(f"{name}: A/A has confirmed drift")
        if bound > math.log1p(cap):
            reasons.append(f"{name}: A/A resolution exceeds {cap:.0%} cap")
        if bound <= math.log1p(cap):
            frozen_metrics[name] = {**metrics[name], "epsilon": math.expm1(bound)}
    if reasons:
        return {
            "schema_version": 1,
            "phase": "calibrate",
            "status": "INCONCLUSIVE",
            "reasons": reasons,
            "metrics": intervals,
        }
    frozen = {
        "schema_version": 1,
        "method": METHOD,
        "protocol": protocol,
        "metrics": frozen_metrics,
        "aa_samples": document["samples"],
    }
    # Copy into JSON-owned data so later caller mutations cannot alter a freeze.
    frozen = json.loads(json.dumps(frozen, allow_nan=False))
    return {
        "schema_version": 1,
        "phase": "calibrate",
        "status": "PASS",
        "metrics": intervals,
        "frozen_protocol": frozen,
        "protocol_fingerprint": _fingerprint(frozen),
    }


def _grade_lm_release(result, direction):
    # Convert a latency increase or throughput loss to the common log scale.
    def limit(fraction):
        return math.log1p(fraction) if direction == "lower" else -math.log1p(-fraction)

    lower, upper = result["ci_log_lower"], result["ci_log_upper"]
    result["target"] = 0.02
    result["ceiling"] = 0.05
    result["target_met"] = upper <= limit(result["target"])
    if lower > limit(result["ceiling"]):
        result.update(status="FAIL", reason="confirmed regression exceeds the 5% ceiling")
    elif upper <= limit(result["ceiling"]):
        result.update(status="PASS", reason="upper bound is within the 5% ceiling")
    else:
        result.update(status="INCONCLUSIVE", reason="cannot exclude regression beyond the 5% ceiling")


def _evaluate(document):
    _keys(
        document,
        {
            "schema_version",
            "phase",
            "frozen_protocol",
            "protocol_fingerprint",
            "baseline_artifact",
            "candidate_artifact",
            "samples",
        },
        "evaluation document",
    )
    _schema(document)
    frozen = document["frozen_protocol"]
    _keys(
        frozen,
        {"schema_version", "method", "protocol", "metrics", "aa_samples"},
        "frozen_protocol",
    )
    _schema(frozen)
    if frozen["method"] != METHOD:
        raise EvidenceError("unknown frozen method")
    if document["protocol_fingerprint"] != _fingerprint(frozen):
        raise EvidenceError("protocol fingerprint mismatch")
    protocol = frozen["protocol"]
    metrics = _protocol(protocol)
    regenerated = _calibrate(
        {
            "schema_version": 1,
            "phase": "calibrate",
            "protocol": protocol,
            "baseline_artifact": protocol["baseline_artifact"],
            "candidate_artifact": protocol["baseline_artifact"],
            "samples": frozen["aa_samples"],
        }
    )
    if (
        regenerated["status"] != "PASS"
        or regenerated["protocol_fingerprint"] != document["protocol_fingerprint"]
    ):
        raise EvidenceError("frozen protocol does not match its A/A calibration")
    for key in ("baseline_artifact", "candidate_artifact"):
        if document[key] != protocol[key]:
            raise EvidenceError(f"{key} does not match frozen protocol")
    manifest = _samples(document["samples"], metrics)
    aa_manifest = _samples(frozen["aa_samples"], metrics)
    if manifest.keys() & aa_manifest.keys():
        raise EvidenceError("A/B must not reuse A/A run IDs")
    if sorted(Counter(manifest.values()).values()) != sorted(
        Counter(aa_manifest.values()).values()
    ):
        raise EvidenceError(
            "A/B run counts per session must match the frozen A/A design"
        )
    intervals = _intervals(document["samples"], metrics)
    lm_release = protocol.get("regression_policy") == LM_RELEASE_POLICY
    for name, result in intervals.items():
        epsilon = frozen["metrics"][name]["epsilon"]
        result["epsilon"] = epsilon
        if lm_release:
            _grade_lm_release(result, metrics[name]["direction"])
        elif result["ci_log_lower"] > 0:
            result["status"] = "FAIL"
            result["reason"] = "confirmed regression (even if below epsilon)"
        elif result["ci_log_upper"] <= math.log1p(epsilon):
            result["status"] = "PASS"
            result["reason"] = (
                "no confirmed regression; upper bound within A/A resolution"
            )
        else:
            result["status"] = "INCONCLUSIVE"
            result["reason"] = "cannot exclude regression beyond A/A resolution"
    statuses = Counter(result["status"] for result in intervals.values())
    status = (
        "FAIL"
        if statuses["FAIL"]
        else "INCONCLUSIVE"
        if statuses["INCONCLUSIVE"]
        else "PASS"
    )
    return {
        "schema_version": 1,
        "phase": "evaluate",
        "status": status,
        "method": METHOD,
        "family_confidence": CONFIDENCE,
        "protocol_fingerprint": document["protocol_fingerprint"],
        "baseline_artifact": document["baseline_artifact"],
        "candidate_artifact": document["candidate_artifact"],
        "metrics": intervals,
    }


def assess(document) -> dict:
    """Return PASS/FAIL/INCONCLUSIVE/INVALID; only PASS permits CLI exit zero.

    phase=calibrate creates a frozen protocol from A/A data. phase=evaluate
    verifies that protocol and assesses independent A/B data. The caller must
    pin the approved fingerprint externally; a self-consistent document is
    not an authenticated record of a prior experiment.
    """
    try:
        if not isinstance(document, dict):
            raise EvidenceError("document must be an object")
        if document.get("phase") == "calibrate":
            return _calibrate(document)
        if document.get("phase") == "evaluate":
            return _evaluate(document)
        raise EvidenceError("phase must be calibrate or evaluate")
    except (EvidenceError, TypeError, OverflowError) as exc:
        return {"schema_version": 1, "status": "INVALID", "reasons": [str(exc)]}
