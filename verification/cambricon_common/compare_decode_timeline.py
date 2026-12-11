"""Compare the steady decode steps in paired CNPerf model traces."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median


def read_completed(log):
    results = [
        json.loads(line)
        for line in log.splitlines()
        if line.startswith('{"status": "COMPLETED"')
    ]
    if len(results) != 1:
        raise ValueError("expected one completed model result in CNPerf log")
    return results[0]


def time_span(event):
    return event["ts"], event["ts"] + event["dur"]


def active_time(events, start, end):
    intervals = sorted(
        (max(start, lo), min(end, hi))
        for lo, hi in map(time_span, events)
        if lo < end and hi > start
    )
    covered_until, total = start, 0.0
    for lo, hi in intervals:
        if hi > covered_until:
            total += hi - max(lo, covered_until)
            covered_until = hi
    return total


def signature(event):
    return event["cat"], event["name"], event["args"].get("bytes")


def inspect(root, decode_steps, old_hash, new_hash):
    timechart = (root / "chart/timechart_data.json").read_bytes()
    log = (root / "run.log").read_bytes()
    model = read_completed(log.decode())
    if len(model["cases"]) != decode_steps + 1:
        raise ValueError(f"unexpected model decode count in {root}")
    if any(case["execution_report"]["mode"] != "eager" for case in model["cases"]):
        raise ValueError(f"expected eager model execution in {root}")
    libraries = dict(model["libraries"])
    ops_hash = libraries.pop("libinfiniops.so")
    if ops_hash != (new_hash if root.name.endswith("-candidate") else old_hash):
        raise ValueError(f"unexpected loaded InfiniOps in {root}")
    events = sorted(
        (e for e in json.loads(timechart)["traceEvents"] if e.get("ph") == "X"),
        key=lambda e: e["ts"],
    )
    device = [
        e for e in events if e.get("cat") in {"kernel", "memcpy", "memset", "notifier"}
    ]
    argmax = [
        e for e in device if e["cat"] == "kernel" and "CambriconArgmaxKernel<" in e["name"]
    ]
    samples = model["screen_samples"]
    if len(argmax) != (len(samples) + 1) * (decode_steps + 1):
        raise ValueError(f"expected one device Argmax per model step in {root}")
    steady_requests = [i for i, sample in enumerate(samples, 1) if not sample["warmup"]]
    if len(steady_requests) < 2:
        raise ValueError(f"expected at least two steady requests in {root}")

    api = [e for e in events if e.get("cat") == ""]
    metrics, sequences = [], []
    for request in steady_requests:
        offset = request * (decode_steps + 1)
        for i in range(offset, offset + decode_steps):
            start, end = time_span(argmax[i])[1], time_span(argmax[i + 1])[1]
            step_device = [e for e in device if e["ts"] >= start and e["ts"] < end]
            if start >= end or not step_device or step_device[-1] is not argmax[i + 1]:
                raise ValueError(f"unexpected device ordering in {root}")
            sequences.append([signature(e) for e in step_device])
            busy = active_time(device, start, end)
            step_api = [e for e in api if e["ts"] >= start and e["ts"] < end]
            counts = Counter(e["name"] for e in step_api)
            device_or_api = active_time(device + api, start, end)
            metrics.append({
                "decode_span_us": end - start,
                "device_active_us": busy,
                "device_gap_us": end - start - busy,
                "device_gap_with_driver_api_us": device_or_api - busy,
                "device_gap_without_driver_api_us": end - start - device_or_api,
                "driver_api_active_us": active_time(api, start, end),
                "driver_api_calls": sum(counts.values()),
                "driver_kernel_calls": counts["cnInvokeKernel"],
                "driver_queue_sync_calls": counts["cnQueueSync"],
            })
    return {
        "fixture": model["locked_fixture"],
        "cases": model["cases"],
        "libraries": libraries,
        "sequences": sequences,
        "median_step": {name: median(step[name] for step in metrics) for name in metrics[0]},
        "steps": len(metrics),
        "timechart_sha256": hashlib.sha256(timechart).hexdigest(),
        "model_log_sha256": hashlib.sha256(log).hexdigest(),
        "shared_memory_errors": log.count(b"No space left on device"),
    }


def compare(root, pairs, decode_steps, old_hash, new_hash):
    rows = []
    reference = None
    for pair in range(pairs):
        old_slot = pair % 2
        old = inspect(root / f"ab-{pair}-{old_slot}-old", decode_steps, old_hash, new_hash)
        candidate = inspect(
            root / f"ab-{pair}-{1-old_slot}-candidate", decode_steps, old_hash, new_hash
        )
        names = ("fixture", "cases", "steps", "sequences")
        old_reference = {name: old.pop(name) for name in names}
        candidate_reference = {name: candidate.pop(name) for name in names}
        if old_reference != candidate_reference:
            differences = [name for name in names if old_reference[name] != candidate_reference[name]]
            raise ValueError(f"pair {pair} differs in {differences}")
        if reference is None:
            reference = old_reference
        elif reference != old_reference:
            raise ValueError(f"pair {pair} changed fixture, model observations or device sequence")
        for name in ("libinfinirt.so", "libinfiniccl.so"):
            if old["libraries"][name] != candidate["libraries"][name]:
                raise ValueError(f"pair {pair} changed {name}")
        rows.append({"pair": pair, "old": old, "candidate": candidate})
    stats = {}
    for name in rows[0]["old"]["median_step"]:
        old = [row["old"]["median_step"][name] for row in rows]
        new = [row["candidate"]["median_step"][name] for row in rows]
        delta = [b - a for a, b in zip(old, new)]
        stats[name] = {
            "old_process_median": median(old),
            "candidate_process_median": median(new),
            "paired_delta_median": median(delta),
            "paired_delta_range": [min(delta), max(delta)],
        }
    return {
        "fixture_sha256": reference["fixture"],
        "model_steps_with_matching_logits_tokens_and_mode": len(reference["cases"]),
        "matching_trace_steps_per_process": reference["steps"],
        "ops_sha256": {"old": old_hash, "candidate": new_hash},
        "profiled_metrics": stats,
        "process_pairs": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--decode-steps", type=int, required=True)
    parser.add_argument("--old-ops", required=True)
    parser.add_argument("--candidate-ops", required=True)
    args = parser.parse_args()
    if args.pairs <= 0 or args.decode_steps <= 0:
        parser.error("pairs and decode steps must be positive")
    result = compare(args.root, args.pairs, args.decode_steps, args.old_ops, args.candidate_ops)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
