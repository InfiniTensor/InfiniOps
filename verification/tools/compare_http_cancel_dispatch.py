#!/usr/bin/env python3
"""Compare HTTP peer outputs under matching scheduler and physical page traces."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conformance.io import parse_json, read_json, write_json
from tools.qualify_lm_http_performance import require


def cancellation_observations(directory):
    report = read_json(directory / "result.json")
    require(report["status"] == "COMPLETED", f"Incomplete HTTP result: {directory}")
    require((directory / "server.exit").read_text().strip() == "0",
            f"HTTP server failed: {directory}")
    initial = read_json(directory / "server-identity.json")
    closed = read_json(directory / "closed.json")
    require(initial["native"] == closed["native"], f"Runtime mapping changed: {directory}")

    prompts = [item["usage"]["prompt_tokens"] for item in report["plain"]]
    require(len(prompts) == len(set(prompts)) == 3 and all(type(n) is int for n in prompts),
            f"Expected three distinguishable prompts: {directory}")
    opened, drained = report["dispatch_windows"]["cancel"]
    require(type(opened) is int and type(drained) is int and opened < drained,
            f"Invalid cancellation trace window: {directory}")
    pages = report["after_cancel"]["final"]
    require(pages["usable"] == pages["total"] and pages["pending_frees"] == 0 and not pages["active"],
            f"Cancellation did not release the cache: {directory}")
    with (directory / "dispatch.jsonl").open(encoding="utf-8") as stream:
        events = [parse_json(line) for line in stream]
    timestamps = [event["at_ns"] for event in events]
    require(timestamps == sorted(timestamps), f"Out-of-order dispatch trace: {directory}")
    events = [event for event in events if opened <= event["at_ns"] <= drained]
    canceled_id = report["disconnect_request_id"]
    require(any(canceled_id in line and ("was cancelled" in line or "Client disconnected" in line)
                for line in report["original_disconnect_log_lines"]),
            f"HTTP service cancellation is absent from the report: {directory}")
    require(any(row["id"] == canceled_id and row["prompt"] == prompts[1]
                for event in events for row in event["requests"]),
            f"Cancelled request is absent from the trace: {directory}")
    require(len(report["peers"]) == 2, f"Incomplete cancellation response: {directory}")

    observations = []
    for prompt, output in zip((prompts[0], prompts[2]), report["peers"]):
        signature = tuple(
            (event["prefill"], tuple(
                (row["prompt"], row["generated"], tuple(row["pages"])) for row in event["requests"]
            ))
            for event in events if any(row["prompt"] == prompt for row in event["requests"])
        )
        require(signature, f"Peer is absent from the trace: {directory}")
        observations.append(((prompt, signature), output))
    return observations


def group_runs(directories):
    grouped = defaultdict(list)
    for directory in directories:
        for signature, output in cancellation_observations(directory):
            grouped[signature].append((directory, output))
    return grouped


def compare(baseline, candidate):
    baseline = [path.resolve(strict=True) for path in baseline]
    candidate = [path.resolve(strict=True) for path in candidate]
    require(len(set(baseline + candidate)) == len(baseline) + len(candidate),
            "Each input must identify a distinct process run")
    old, new = group_runs(baseline), group_runs(candidate)
    matched_prompts = set()
    matched_pairs = 0
    differences = []
    for signature in old.keys() & new.keys():
        prompt = signature[0]
        matched_prompts.add(prompt)
        for (before, old_output), (after, new_output) in product(old[signature], new[signature]):
            matched_pairs += 1
            if old_output != new_output:
                differences.append({
                    "baseline": str(before), "candidate": str(after), "prompt_tokens": prompt,
                })
    expected_prompts = {signature[0] for signature in old.keys() | new.keys()}
    if differences:
        status = "MATCHED_DISPATCH_OUTPUT_DIFFER"
    elif len(expected_prompts) != 2 or matched_prompts != expected_prompts:
        status = "INSUFFICIENT_MATCHED_DISPATCH"
    else:
        status = "MATCHED_CANCEL_DISPATCH_OUTPUTS_AGREE"
    return {
        "status": status,
        "baseline_runs": len(baseline),
        "candidate_runs": len(candidate),
        "matched_pairs": matched_pairs,
        "matched_distinct_dispatches": len(old.keys() & new.keys()),
        "baseline_only_dispatches": len(old.keys() - new.keys()),
        "candidate_only_dispatches": len(new.keys() - old.keys()),
        "matched_prompt_tokens": sorted(matched_prompts),
        "unmatched_prompt_tokens": sorted(expected_prompts - matched_prompts),
        "differences": sorted(differences, key=lambda diff: (
            diff["baseline"], diff["candidate"], diff["prompt_tokens"]
        )),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = compare(args.baseline, args.candidate)
        write_json(args.output, report)
    except (KeyError, OSError, TypeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2
    print(report["status"])
    return 0 if report["status"] == "MATCHED_CANCEL_DISPATCH_OUTPUTS_AGREE" else 1


if __name__ == "__main__":
    sys.exit(main())
