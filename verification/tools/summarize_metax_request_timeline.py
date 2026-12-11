#!/usr/bin/env python3
"""Stream a MACA mcTracer JSON timeline into request-level host and device spans."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import json
import mmap
from pathlib import Path
import re
import statistics


MARKER = re.compile(
    rb'"ph":\s*"X",\s*"ts":\s*(\d+),\s*"dur":\s*(\d+),\s*'
    rb'"name":\s*"(METAX_OLD_REQUEST_\d{2}(?:_RESET|_MODEL|_PREFILL_DONE)?)",\s*"pid":\s*5'
)


def events(path):
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as stream:
        buffer = stream.read(1 << 20)
        index = buffer.index("[") + 1
        while True:
            while index < len(buffer) and buffer[index] in " \n\r\t,":
                index += 1
            if index == len(buffer):
                buffer = stream.read(1 << 20)
                index = 0
                if not buffer:
                    raise ValueError("Timeline array did not close")
                continue
            if buffer[index] == "]":
                return
            try:
                value, end = decoder.raw_decode(buffer, index)
            except json.JSONDecodeError:
                more = stream.read(1 << 20)
                if not more:
                    raise
                buffer, index = buffer[index:] + more, 0
            else:
                yield value
                index = end


def phases(path):
    with path.open("rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
        markers = {name.decode(): (int(ts), int(ts) + int(duration))
                   for ts, duration, name in MARKER.findall(mapped)}
    if len(markers) != 140:
        raise ValueError(f"Expected four markers on each of 35 requests, found {len(markers)}")
    spans = []
    for i in range(1, 36):
        request = f"METAX_OLD_REQUEST_{i:02d}"
        left, right = markers[request]
        reset = markers[request + "_RESET"]
        model = markers[request + "_MODEL"]
        middle = markers[request + "_PREFILL_DONE"][0]
        if not left <= reset[0] < reset[1] < model[0] < middle < model[1] <= right:
            raise ValueError(f"Inconsistent timestamps for {request}")
        spans.extend([(reset[0], reset[1], i, "reset"),
                      (model[0], middle, i, "prefill"), (middle, model[1], i, "decode")])
    return sorted(spans)


def union_length(intervals):
    size = right = 0
    for start, end in sorted(intervals):
        size += max(0, end - max(start, right))
        right = max(right, end)
    return size


def group(event, kernel_pid, copy_pid):
    pid, name = event.get("pid"), event.get("name", "")
    if pid == kernel_pid:
        return "kernel"
    if pid == copy_pid:
        return "copy"
    if pid != 1:
        return None
    if "Synchronize" in name:
        return "host_synchronize"
    if any(item in name for item in ("Launch", "MemcpyAsync", "MemsetAsync")):
        return "host_enqueue"
    if any(item in name for item in ("Malloc", "Free")):
        return "host_allocation_or_free"
    return "host_other_api"


def summarize(path, gpu):
    spans = phases(path)
    starts = [entry[0] for entry in spans]
    kernel_pid = 2 + 256 * gpu
    copy_pid = 3 + 256 * gpu
    batches = [defaultdict(list) for _ in spans]
    queue_delays = [[] for _ in spans]
    event_count = 0
    for event in events(path):
        event_count += 1
        kind = group(event, kernel_pid, copy_pid)
        if kind is None or event.get("ph") != "X" or event.get("dur", 0) <= 0:
            continue
        ts = int(event["ts"])
        end = ts + int(event["dur"])
        index = max(0, bisect_right(starts, ts) - 1)
        while index < len(spans) and spans[index][0] < end:
            start, stop, _, _ = spans[index]
            if ts < stop:
                batches[index][kind].append((max(start, ts), min(stop, end)))
                submit = event.get("args", {}).get("submit_ts")
                if kind == "kernel" and start <= ts < stop and submit and submit <= ts:
                    queue_delays[index].append(ts - submit)
            index += 1
    result = {}
    for index, (start, end, request, phase) in enumerate(spans):
        kinds = batches[index]
        if not (kinds.get("kernel") or kinds.get("copy")) or not any(key.startswith("host_") for key in kinds):
            raise ValueError(f"Missing device or host observations in request {request} {phase}")
        result.setdefault(request, {})[phase] = {
            "marked_wall_ns": end - start,
            "device_active_union_ns": union_length(kinds.get("kernel", []) + kinds.get("copy", [])),
            "counts": {key: len(values) for key, values in kinds.items()},
            "union_ns": {key: union_length(values) for key, values in kinds.items()},
            "kernel_submit_to_start_median_ns": (
                statistics.median(queue_delays[index]) if queue_delays[index] else None
            ),
        }
    return {"trace_events": event_count, "device_ordinal": gpu, "kernel_pid": kernel_pid,
            "copy_pid": copy_pid, "requests": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("--gpu", required=True, type=int)
    args = parser.parse_args()
    print(json.dumps(summarize(args.timeline, args.gpu), indent=2, allow_nan=False))
