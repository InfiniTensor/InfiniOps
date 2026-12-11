#!/usr/bin/env python3
"""Trace old-wheel ACL calls during the public Qwen3 cache reset interval."""

import argparse
import ctypes
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import benchmark_lm as benchmark
from probe_metax_lm_checkpoint import SCREEN_WARMUP_REQUESTS
from validate_lm_moe_ep import request_prompt_rows


class Event(ctypes.Structure):
    _fields_ = [("start_ns", ctypes.c_uint64), ("end_ns", ctypes.c_uint64),
                ("bytes", ctypes.c_uint64), ("kind", ctypes.c_int),
                ("detail", ctypes.c_int), ("status", ctypes.c_int)]


def trace_latency(engine, cache, core, config, validated, repeats):
    tracer = ctypes.CDLL(None)
    begin = tracer.infiniops_trace_reset_begin
    begin.argtypes, begin.restype = (), None
    end = tracer.infiniops_trace_reset_end
    end.argtypes, end.restype = (ctypes.POINTER(Event), ctypes.c_size_t), ctypes.c_size_t
    buffer = (Event * 1024)()
    request, = validated
    length, batch = request["prompt_length"], request["batch"]
    decode = len(request["steps"]) - 1
    prompt_rows = request_prompt_rows(config, length, batch)
    token_reference = [item["tokens"] for item in request["steps"]]
    report_reference = [item["execution"] for item in request["steps"]]
    samples, traces = [], []
    for index in range(SCREEN_WARMUP_REQUESTS + repeats):
        core.sync_device()
        begin()
        start = perf_counter_ns()
        try:
            engine.reset_cache(cache(batch))
            core.sync_device()
        finally:
            finish = perf_counter_ns()
            count = end(buffer, len(buffer))
        if not 0 < count <= len(buffer):
            raise ValueError(f"Incomplete reset ACL trace: {count} events")
        events = [[event.kind, event.start_ns, event.end_ns, event.bytes, event.detail, event.status]
                  for event in buffer[:count]]
        if any(status or not start <= first <= last <= finish for _, first, last, _, _, status in events):
            raise ValueError("Reset ACL trace escaped its timing interval or contains a vendor error")
        traces.append({"index": index, "start_ns": start, "end_ns": finish, "events": events})
        _, metadata = benchmark.request_inputs(core, {"batch_size": batch, "decode_tokens": decode,
                                                      "prompt_token_ids": prompt_rows[0]})
        prompt = core.from_list(prompt_rows, dtype=core.int64)
        durations, output_ids, reports = benchmark.timed_request(
            engine, prompt, metadata, core.sync_device, batch_size=batch,
        )
        if len({output.data_ptr() for output in output_ids}) != len(output_ids):
            raise ValueError("Temporary token outputs share storage across steps")
        if [output.to_numpy().reshape(-1).tolist() for output in output_ids] != token_reference:
            raise ValueError("Timed request changed the validated tokens")
        if [dict(report) for report in reports] != report_reference:
            raise ValueError("Timed request changed the validated execution route")
        samples.append({"warmup": index < SCREEN_WARMUP_REQUESTS, "reset_ns": finish - start, **durations})
    print("RESET_ACL_TRACE " + json.dumps(traces, separators=(",", ":")), flush=True)
    return [{"batch": batch, "prompt_length": length, "decode_steps": decode, "samples": samples}]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "site", "model", "lock"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    args.artifact = "baseline"
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import probe_ascend_published_performance as worker

    # Only the diagnostic process substitutes the timing observer.
    worker.screen_latency = trace_latency
    worker.run(args)
