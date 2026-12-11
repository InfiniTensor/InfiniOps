#!/usr/bin/env python3
"""Capture a diagnostic timeline around consecutive requests in one old-wheel process."""

import argparse
from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path
import runpy
from time import monotonic_ns, perf_counter_ns, process_time_ns, thread_time_ns
from types import SimpleNamespace


class Markers:
    def __init__(self, enabled):
        self.push = self.pop = self.point = None
        self.calls = []
        if enabled:
            tools = ctypes.CDLL("/opt/maca/lib/libmcToolsExt.so")
            self.push = tools.mctxRangePushA
            self.push.argtypes = (ctypes.c_char_p,)
            self.push.restype = ctypes.c_int
            self.pop = tools.mctxRangePop
            self.pop.argtypes = ()
            self.pop.restype = ctypes.c_int
            self.point = tools.mctxMarkA
            self.point.argtypes = (ctypes.c_char_p,)
            self.point.restype = None

    def measure(self, function, *args):
        start = perf_counter_ns()
        result = function(*args)
        self.calls.append(perf_counter_ns() - start)
        return result

    @contextmanager
    def span(self, name):
        if self.push is not None:
            level = self.measure(self.push, name.encode("ascii"))
            if level < 0:
                raise RuntimeError(f"Tracer did not attach for {name}")
        try:
            yield
        finally:
            if self.pop is not None:
                self.measure(self.pop)

    def after_prefill(self, name):
        if self.point is not None:
            self.measure(self.point, (name + "_PREFILL_DONE").encode("ascii"))


class CpuSamples:
    """Time points from the process and Python calling thread, not device time."""

    def __init__(self):
        self.points = []

    def clock(self):
        self.points.append((process_time_ns(), thread_time_ns(), monotonic_ns()))
        return perf_counter_ns()

    def record(self):
        reset_start, reset_end, prefill_start, split, decode_end = self.points
        return {
            phase: {
                "process_ns": end[0] - start[0],
                "caller_ns": end[1] - start[1],
                "start_monotonic_ns": start[2],
                "end_monotonic_ns": end[2],
            }
            for phase, start, end in (
                ("reset", reset_start, reset_end),
                ("prefill", prefill_start, split),
                ("decode", split, decode_end),
            )
        }


def measure_reset_phases(core, engine, cache, batch):
    def timestamp():
        return perf_counter_ns(), process_time_ns(), thread_time_ns()

    before = timestamp()
    core.sync_device()
    start = timestamp()
    engine.reset_cache(cache(batch))
    returned = timestamp()
    core.sync_device()
    finished = timestamp()
    phases = {
        phase: {clock: end[i] - begin[i] for i, clock in enumerate(
            ("wall_ns", "process_ns", "caller_ns"))}
        for phase, begin, end in (
            ("before_reset_sync", before, start),
            ("reset_cache", start, returned),
            ("after_reset_sync", returned, finished),
        )
    }
    return finished[0] - start[0], phases


def screen(markers, cpu_split, benchmark, prompt_rows, engine, cache, core, config,
           reference, repeats, *, reset_split=False):
    case, = reference
    length, batch = case["prompt_length"], case["batch"]
    decode = len(case["steps"]) - 1
    if (length, batch, decode) != (17, 1, 16) or repeats < 1:
        raise ValueError("Expected the fixed eager diagnostic workload")
    rows = prompt_rows(config, length, batch)
    tokens = [step["tokens"] for step in case["steps"]]
    reports = [step["execution"] for step in case["steps"]]
    samples = []
    for index in range(5 + repeats):
        name = f"METAX_OLD_REQUEST_{index + 1:02d}"
        calls = 0
        cpu_samples = CpuSamples() if cpu_split else None
        clock = cpu_samples.clock if cpu_samples else perf_counter_ns

        def synchronize():
            nonlocal calls
            core.sync_device()
            calls += 1
            if calls == 2:
                markers.after_prefill(name)

        with markers.span(name):
            if reset_split:
                reset_ns, reset_phases = measure_reset_phases(core, engine, cache, batch)
            else:
                core.sync_device()
                with markers.span(name + "_RESET"):
                    start = clock()
                    engine.reset_cache(cache(batch))
                    core.sync_device()
                    reset_ns = clock() - start
            _, metadata = benchmark.request_inputs(core, {
                "batch_size": batch, "decode_tokens": decode, "prompt_token_ids": rows[0],
            })
            prompt = core.from_list(rows, dtype=core.int64)
            with markers.span(name + "_MODEL"):
                durations, output_ids, actual_reports = benchmark.timed_request(
                    engine, prompt, metadata, synchronize, clock=clock, batch_size=batch,
                )
            if len({output.data_ptr() for output in output_ids}) != len(output_ids):
                raise ValueError("Temporary token outputs share storage across steps")
            if [output.to_numpy().reshape(-1).tolist() for output in output_ids] != tokens:
                raise ValueError("A timed request changed validated tokens")
            if [dict(report) for report in actual_reports] != reports:
                raise ValueError("A timed request changed validated execution routes")
            sample = {"warmup": index < 5, "reset_ns": reset_ns, **durations}
            if cpu_samples:
                sample["cpu"] = cpu_samples.record()
            if reset_split:
                sample["reset_phases"] = reset_phases
            samples.append(sample)
    print("TRACE_MARKER_OVERHEAD " + json.dumps(markers.calls), flush=True)
    return [{"batch": batch, "prompt_length": length, "decode_steps": decode, "samples": samples}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--site", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--trace", action="store_true")
    mode.add_argument("--cpu-split", action="store_true")
    mode.add_argument("--reset-split", action="store_true",
                      help="observe the reset call and its two existing synchronizations")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if sorted(os.sched_getaffinity(0)) != plan["worker_cpu_list"]:
        raise ValueError("Expected the fixed four worker CPUs")
    base = Path(plan["base"])
    probe = runpy.run_path(str(base / plan["probe"]))
    entry = probe["run"]
    variables = entry.__globals__
    variables["WORKLOADS"] = (tuple(plan["workload"]),)
    markers = Markers(args.trace)
    original_verify_import = variables["verify_import"]

    def verify_wheel(site):
        actual = original_verify_import(site)
        if actual != plan["old_libraries"]:
            raise ValueError("Loaded libraries differ from the old wheel")
        return actual

    variables["verify_import"] = verify_wheel
    variables["screen_latency"] = lambda *values: screen(
        markers, args.cpu_split, variables["benchmark"], variables["request_prompt_rows"], *values,
        reset_split=args.reset_split,
    )
    entry(SimpleNamespace(site=args.site, device="metax", gpu=plan["gpu"], tp_peer_gpu=[], graph=False,
                          model=base / plan["model"], lock=base / plan["model_lock"],
                          extended_context=False, screen_requests=plan["timed_requests"]))


if __name__ == "__main__":
    main()
