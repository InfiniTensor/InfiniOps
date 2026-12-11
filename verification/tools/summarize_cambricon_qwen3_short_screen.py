#!/usr/bin/env python3
"""Summarize the frozen MLU public-Qwen3 screen using process pairs."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


METRICS = ("reset_ns", "prefill_ns", "decode_ns", "request_ns")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_markers(path):
    markers = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("{"):
            value = json.loads(line)
            status = value["status"]
            require(status not in markers, f"Duplicate {status} marker in {path}")
            markers[status] = value
    return markers


def process_sample(directory, plan, reference):
    """Admit a process after comparing its DSO and correctness records."""
    require((directory / "container.exit").read_text().strip() == "0",
            f"Model process failed: {directory}")
    markers = load_markers(directory / "run.log")
    loaded = markers["LOADED_DSOS"]["paths"]
    require(loaded == reference["loaded"], f"Mapped libraries differ: {directory}")
    run = markers["PUBLISHED_REQUESTS_COMPLETED"]
    original = reference["completed"]
    for field in ("model_lock_sha256", "model_manifest", "model_dtype", "tokenizer_ids",
                  "graph_requested", "libraries", "device", "gpu"):
        require(run[field] == original[field], f"Model or invocation differs: {field}")
    require(run["requests"] == original["requests"][:1],
            f"Untimed numerical or execution validation differs: {directory}")
    screen, = run["latency_screen"]
    require((screen["batch"], screen["prompt_length"], screen["decode_steps"]) ==
            (plan["batch"], plan["prefill_tokens"], plan["decode_steps"]),
            f"Timed shape differs: {directory}")
    samples = screen["samples"]
    duration_flags = [True] * plan["warmups"] + [False] * plan["timed_requests"]
    require([item["warmup"] for item in samples] == duration_flags,
            f"Warmup or timed count differs: {directory}")
    for sample in samples:
        require(all(type(sample[key]) is int and sample[key] > 0 for key in METRICS),
                f"Invalid timed sample: {directory}")
        require(sample["request_ns"] == sample["prefill_ns"] + sample["decode_ns"],
                f"Request timing does not equal its phases: {directory}")
    return {name: statistics.median(x[name] for x in samples if not x["warmup"])
            for name in METRICS}


def phase_summary(pairs):
    if not pairs:
        return None
    result = {}
    for metric in METRICS:
        logs = [math.log(pair["right"][metric] / pair["left"][metric]) for pair in pairs]
        result[metric] = {
            "independent_pairs": len(logs),
            "median_percent": math.expm1(statistics.median(logs)) * 100,
            "observed_pair_percent_range": [math.expm1(edge) * 100 for edge in (min(logs), max(logs))],
        }
    return result


def summarize(job, functional_report):
    plan_path = job / "plan.json"
    plan_data = plan_path.read_bytes()
    plan = json.loads(plan_data)
    reference_data = functional_report.read_bytes()
    require(hashlib.sha256(reference_data).hexdigest() == plan["functional_report_sha256"],
            "Fixed functional comparison changed")
    full_reference = json.loads(reference_data)
    require(full_reference["card"] == f'{plan["gpu"]} {plan["pci_bdf"]}',
            "The card in the functional comparison differs")
    reference = full_reference["results"]["fp32-eager"]
    require(reference["status"] == "identical_requests", "Functional comparison did not pass")
    require(plan["timed_requests"] > 0 and plan["warmups"] >= 0, "Invalid sample count")
    card_file = job / "card.txt"
    controller_exit = int((job / "controller.exit").read_text())
    admitted = card_file.is_file()
    if admitted:
        require(card_file.read_text().strip() == full_reference["card"],
                "Actual measured card differs")
    summaries = {"aa": [], "ab": []}
    missing = []
    for pair in plan["orders"]:
        phase = pair["id"].split("-")[0]
        arts = pair["artifacts"]
        require(sorted(arts) == (["old", "old"] if phase == "aa" else ["candidate", "old"]),
                f"Unexpected pair order: {pair}")
        devices = []
        for side, artifact in enumerate(arts):
            label = f'{pair["id"]}-{side}-{artifact}'
            directory = job / label
            if not (directory / "container.exit").is_file():
                missing.append(label)
                continue
            require(admitted, "Found samples without recorded device admission")
            devices.append(process_sample(directory, plan, reference[artifact]))
        if len(devices) == 2:
            if phase == "ab" and arts[0] == "candidate":
                devices.reverse()
            summaries[phase].append({"id": pair["id"], "left": devices[0], "right": devices[1]})
    complete = controller_exit == 0 and not missing
    return {
        "status": "DIAGNOSTIC_COMPLETE" if complete else "DIAGNOSTIC_INCOMPLETE",
        "admitted": admitted,
        "controller_exit": controller_exit,
        "plan_sha256": hashlib.sha256(plan_data).hexdigest(),
        "unmeasured_processes": missing,
        "pairs_ns": summaries,
        "paired_effects": {phase: phase_summary(rows) for phase, rows in summaries.items()},
        "formal_qualification": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("functional_report", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.job, args.functional_report), indent=2, allow_nan=False))
