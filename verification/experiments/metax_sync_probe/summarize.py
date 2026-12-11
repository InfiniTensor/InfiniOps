"""Attribute complete native synchronization spans to fixed request phases."""

import argparse
import bisect
import csv
import json
from pathlib import Path


def summarize(timeline, ledger):
    with timeline.open(encoding="utf-8") as stream:
        reports = [json.loads(row) for row in stream if row.startswith("{")]
    report, = (report for report in reports if report.get("status") == "PUBLISHED_REQUESTS_COMPLETED")
    screening, = report["latency_screen"]
    samples = screening["samples"]
    windows = [
        (sample["cpu"][phase]["start_monotonic_ns"], sample["cpu"][phase]["end_monotonic_ns"],
         index, phase)
        for index, sample in enumerate(samples)
        for phase in ("reset", "prefill", "decode")
    ]
    if any(start >= end for start, end, *_ in windows) or any(
        previous[1] > current[0] for previous, current in zip(windows, windows[1:])
    ):
        raise ValueError("invalid or overlapping request windows")
    ends = [window[1] for window in windows]
    attributed = [{phase: {} for phase in ("reset", "prefill", "decode")} for _ in samples]
    uncovered = 0
    straddled = 0
    with ledger.open(encoding="utf-8") as stream:
        attempts_name, attempts, capacity_name, capacity = stream.readline().strip().split("\t")
        if (attempts_name, capacity_name) != ("attempts", "capacity") or int(attempts) > int(capacity):
            raise ValueError("invalid or saturated synchronization ledger")
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if not rows or len(rows) != int(attempts):
        raise ValueError("empty or missing synchronization records")
    for row in rows:
        if row["api"] not in ("stream", "device"):
            raise ValueError("invalid or unfinished synchronization record")
        start, end = int(row["start_wall_ns"]), int(row["end_wall_ns"])
        cpu_start, cpu_end = int(row["start_cpu_ns"]), int(row["end_cpu_ns"])
        if not (0 < start <= end and 0 < cpu_start <= cpu_end):
            raise ValueError("invalid synchronization timestamps")
        slot = bisect.bisect_right(ends, start)
        if slot == len(windows) or windows[slot][0] >= end:
            uncovered += 1
            continue
        lo, hi, index, phase = windows[slot]
        if start < lo or end > hi:
            straddled += 1
            continue
        group = f'{row["api"]}/{row["tid"]}'
        counter = attributed[index][phase].setdefault(
            group, {"calls": 0, "failed": 0, "wall_ns": 0, "thread_cpu_ns": 0},
        )
        counter["calls"] += 1
        counter["failed"] += int(row["status"]) != 0
        counter["wall_ns"] += end - start
        counter["thread_cpu_ns"] += cpu_end - cpu_start
    return {
        "recorded": len(rows), "uncovered": uncovered, "straddled": straddled,
        "requests": [
            {"index": index + 1, "warmup": sample["warmup"],
             "decode_ns": sample["decode_ns"], "process_cpu_ns": sample["cpu"]["decode"]["process_ns"],
             "decode_exceeds_100ms": sample["decode_ns"] > 100_000_000,
             "sync_by_api_and_thread": stats}
            for index, (sample, stats) in enumerate(zip(samples, attributed))
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("ledger", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.timeline, args.ledger), indent=2))


if __name__ == "__main__":
    main()
