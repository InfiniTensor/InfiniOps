"""Audit explicit-randomness sampling through the fixed InfiniLM native engine."""

import hashlib
import json
import math
import struct

from .probe_metax_lm_checkpoint import SAMPLE_RANDOM_VALUES
from .verify_hygon_lm_pair import validate_execution_report


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def validate_run(log, logits, *, libraries, fixture, decode_steps, cache_length,
                 device, sampled):
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()
               if line.startswith('{"status": "STEP"') or
               line.startswith('{"status": "COMPLETED"') or
               line.startswith('{"status": "FAILED"')]
    steps = decode_steps + 1
    require([row["status"] for row in records] == ["STEP"] * steps + ["COMPLETED"],
            "Incomplete or ambiguous sampling run")
    report = records[-1]
    require(report["libraries"] == libraries and report["locked_fixture"] == fixture,
            "Sampling run loaded a different wheel or fixture")
    require(report["cache_length"] == cache_length and report["device_admission"] == device,
            "Sampling run differs from the frozen device or cache")
    require(records[:-1] == [{"status": "STEP", **row} for row in report["cases"]],
            "Sampling step records disagree with completion")

    payload = logits.read_bytes()
    width = 512 * 2
    require(len(payload) == steps * width and
            report["logits_output"] == {
                "format": "<e", "shape": [steps, 512], "sha256": digest(payload),
            }, "Incomplete or misidentified float16 logits")
    nongreedy_steps = 0
    for i, row in enumerate(report["cases"]):
        validate_execution_report(row["execution_report"])
        require(row["execution_report"]["mode"] == "eager", "Unexpected model execution mode")
        values_bytes = payload[i * width:(i + 1) * width]
        values = struct.unpack("<512e", values_bytes)
        require(row["phase"] == ("prefill" if i == 0 else "decode") and
                row["logits_sha256"] == digest(values_bytes) and all(map(math.isfinite, values)),
                f"Step {i}: invalid logits")
        token = row["token"]
        require(type(token) is int and 0 <= token < len(values), f"Step {i}: invalid token")
        greedy = max(range(len(values)), key=values.__getitem__)
        if sampled:
            require(row["sampling"] == {
                "temperature": 0.75, "top_k": 8, "top_p": 0.9,
                "random_values": [SAMPLE_RANDOM_VALUES[i % len(SAMPLE_RANDOM_VALUES)]],
            }, f"Step {i}: explicit randomness or sampling options changed")
            require(row["greedy_token"] == greedy and
                    values[token] >= sorted(values, reverse=True)[7],
                    f"Step {i}: sampled token lies outside the observed top-k domain")
            nongreedy_steps += token != greedy
        else:
            require("sampling" not in row and token == greedy,
                    f"Step {i}: greedy control did not match argmax")
    require(not sampled or nongreedy_steps, "Sampling run never diverged from greedy")
    return report["cases"], payload, nongreedy_steps


def compare_runs(runs):
    """Match the greedy control and both fresh processes with fixed RNG inputs."""
    require(set(runs) == {"baseline", "candidate"} and
            all(set(arm) == {"greedy", "sample", "repeat"} for arm in runs.values()),
            "Expected both releases, the greedy control and two identical sampling requests")
    baseline, candidate = runs["baseline"], runs["candidate"]
    require(baseline["greedy"] == candidate["greedy"], "Greedy control diverged")
    require(baseline["sample"] == baseline["repeat"] ==
            candidate["sample"] == candidate["repeat"], "Seeded sampling or full logits diverged")
    return {
        "status": "FIXED_LM_SAMPLING_PAIR_MATCHED",
        "fresh_processes": 6,
        "logits_and_execution_steps_per_process": len(baseline["sample"][0]),
        "non_greedy_steps_per_sampling_run": baseline["sample"][2],
    }
