#!/usr/bin/env python3
"""Observe old/old affinity pairs with process and device telemetry on an idle C500."""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import re
import runpy
import statistics
import subprocess
import sys
import threading
import time


NARROW = "36-39"
OBSERVER = 40
PAIRS = 8
INTERVAL = 0.2


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as sink:
        json.dump(value, sink, indent=2, allow_nan=False)
        sink.write("\n")


def measure_thread(path):
    stat = (path / "stat").read_text().rsplit(") ", 1)[-1].split()
    status = (path / "status").read_text()
    switches = {
        key: int(value) for key, value in re.findall(
            r"^(voluntary_ctxt_switches|nonvoluntary_ctxt_switches):\s*(\d+)$", status, re.M
        )
    }
    sched = list(map(int, (path / "schedstat").read_text().split()))
    return {"name": (path / "comm").read_text().strip(),
            "cpu": int(stat[36]), "cpu_ticks": int(stat[11]) + int(stat[12]),
            "schedstat": sched, **switches}


def cpu_sample(pid):
    threads = {}
    for path in Path(f"/proc/{pid}/task").glob("*"):
        try:
            threads[path.name] = measure_thread(path)
        except FileNotFoundError:
            continue
    cpus = sorted({item["cpu"] for item in threads.values()})
    frequencies = {}
    for cpu in cpus:
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq")
        if path.is_file():
            frequencies[cpu] = int(path.read_text())
    cpu_stats = {}
    active = set(cpus) | {36, 37, 38, 39, 116, 117, 118, 119}
    for line in Path("/proc/stat").read_text().splitlines():
        name, *counters = line.split()
        if name.startswith("cpu") and name[3:].isdigit() and int(name[3:]) in active:
            cpu_stats[int(name[3:])] = list(map(int, counters))
    return {"monotonic_ns": time.monotonic_ns(), "pid": pid,
            "affinity": sorted(os.sched_getaffinity(pid)), "threads": threads,
            "cpufreq_khz": frequencies, "cpu_stat": cpu_stats,
            "cpu_pressure": Path("/proc/pressure/cpu").read_text().splitlines()}


def device_clock(gpu):
    start = time.monotonic_ns()
    result = subprocess.run(["mx-smi", "-i", str(gpu), "--show-clock"], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            check=False, timeout=2)
    return {
        "start_ns": start, "end_ns": time.monotonic_ns(), "exit": result.returncode,
        "frequencies_mhz": {name: int(mhz) for name, mhz in re.findall(
            r"^\s+(XCORE|MC|VPUE|VPUD)\s+: (\d+) MHz", result.stdout, re.M
        )},
    }


def run_arm(output, label, affinity, plan, controller, launch, site, environment, snapshot):
    snapshot(plan, output, f"{label}-admission-1")
    time.sleep(2)
    snapshot(plan, output, f"{label}-admission-2")
    log = output / f"{label}.log"
    estimates, clock_samples, markers = [], [], {}

    def record_output(stream):
        with log.open("x", encoding="utf-8") as sink:
            for line in stream:
                if line.strip() == "SCREEN_LATENCY":
                    markers["latency_start_ns"] = time.monotonic_ns()
                if line.startswith('{"status":'):
                    markers["result_ns"] = time.monotonic_ns()
                sink.write(line)

    argv = ["taskset", "-c", affinity, sys.executable, "-u", str(controller),
            str(launch), "--worker", str(site)]
    with subprocess.Popen(argv, text=True, encoding="utf-8", errors="replace",
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=environment) as proc:
        reader = threading.Thread(target=record_output, args=(proc.stdout,))
        reader.start()
        last_gpu = 0
        outstanding = None
        timeout = time.monotonic() + 150
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as clocks:
            while proc.poll() is None:
                if time.monotonic() > timeout:
                    proc.kill()
                    raise RuntimeError(f"Workload {label} timed out")
                if "latency_start_ns" in markers and "result_ns" not in markers:
                    try:
                        estimates.append(cpu_sample(proc.pid))
                    except ProcessLookupError:
                        pass
                    if outstanding and outstanding.done():
                        clock_samples.append(outstanding.result())
                        outstanding = None
                    now = time.monotonic()
                    if not outstanding and now - last_gpu >= 1:
                        outstanding = clocks.submit(device_clock, plan["gpu"])
                        last_gpu = now
                time.sleep(INTERVAL)
            if outstanding:
                clock_samples.append(outstanding.result())
        reader.join()
    snapshot(plan, output, f"{label}-released")
    raw, = [json.loads(line) for line in log.read_text().splitlines() if line.startswith('{"status":')]
    if (proc.returncode != 0 or raw["status"] != "PUBLISHED_REQUESTS_COMPLETED"
            or raw["libraries"] != plan["old_libraries"] or raw["graph_requested"]
            or raw["model_manifest"] != plan["model_manifest_sha256"]
            or raw["model_lock_sha256"] != plan["model_lock_sha256"]):
        raise RuntimeError(f"Incorrect workload identity or status: {label}")
    case, = raw["latency_screen"]
    samples = [s for s in case["samples"] if not s["warmup"]]
    if len(case["samples"]) != plan["warmups"] + plan["timed_requests"] or not estimates or not clock_samples:
        raise RuntimeError(f"Missing request samples or in-process telemetry: {label}")
    if any(set(item["affinity"]) != set(expand_cpus(affinity)) for item in estimates):
        raise RuntimeError(f"Worker escaped its frozen affinity: {label}")
    write_json(output / f"{label}.telemetry.json", {
        **markers, "cpu": estimates, "device_clocks": clock_samples,
    })
    return ({key: statistics.median(item[key] for item in samples)
            for key in plan["protocol"]["metrics"]}, raw["requests"])


def expand_cpus(value):
    for part in value.split(","):
        numbers = [int(number) for number in part.split("-")]
        yield from range(numbers[0], numbers[-1] + 1)


def run(output, baseline):
    lock = baseline / "plan.json"
    plan = read_json(lock)
    base = Path(plan["base"])
    controller = baseline / "controller.py"
    import fcntl

    with (base / f".c500-{plan['gpu']}-conformance-lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
        probe = runpy.run_path(str(controller))
        if probe["sha256"](controller) != (baseline / "controller.sha256").read_text().strip():
            raise RuntimeError("Frozen worker controller changed")
        if Path(f"/sys/bus/pci/devices/{plan['pci_bdf']}/local_cpulist").read_text().strip() != plan["cpu_affinity"]:
            raise RuntimeError("Device topology changed")
        if not set(expand_cpus(NARROW)) <= set(expand_cpus(plan["cpu_affinity"])) or +                OBSERVER in set(expand_cpus(plan["cpu_affinity"])):
            raise RuntimeError("Observer or narrow worker CPU locality does not match the fixture")
        for filename, expected in plan["source_hashes"].items():
            if probe["sha256"](base / filename) != expected:
                raise RuntimeError(f"Workload helper changed: {filename}")
        old, = [name for name, digest in plan["wheels"].items()
                if digest == plan["protocol"]["baseline_artifact"]]
        if probe["sha256"](base / old) != plan["protocol"]["baseline_artifact"]:
            raise RuntimeError("Fixed old wheel changed")
        os.sched_setaffinity(0, {OBSERVER})
        site = baseline / "left-site"
        env = os.environ.copy()
        for key in ("LD_PRELOAD", "CUDA_VISIBLE_DEVICES", "MACA_VISIBLE_DEVICES",
                    "HIP_VISIBLE_DEVICES", "PYTHONHOME"):
            env.pop(key, None)
        libs = [site / "infinilm/_lib", *(base / n for n in plan["native_paths"])]
        env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   LD_LIBRARY_PATH=os.pathsep.join(map(str, libs)),
                   PYTHONPATH=os.pathsep.join(str(base / p) for p in plan["python_paths"]))
        aff = {"broad": plan["cpu_affinity"], "narrow": NARROW}
        write_json(output / "diagnostic-plan.json", {
            "pairs": PAIRS, "affinity": aff, "observer_cpu": OBSERVER,
            "sample_interval_seconds": INTERVAL, "clock_minimum_interval_seconds": 1,
            "reference_wheel": plan["protocol"]["baseline_artifact"], "same_fixed_installation": str(site),
            "release_calibration_resolution": 0.01, "formal_candidate_measurements": 0,
            "scope": "Old/old environment diagnosis with in-process telemetry. Separate from formal samples.",
        })
        reference = read_json(baseline / "correctness-reference.json")
        for pair in range(1, PAIRS + 1):
            order = ["broad", "narrow"] if pair % 2 else ["narrow", "broad"]
            medians = {}
            for role in order:
                label = f"p{pair:02d}-{role}"
                medians[role], actual = run_arm(output, label, aff[role], plan, controller,
                                                lock, site, env, probe["snapshot"])
                if actual != reference:
                    raise RuntimeError(f"Frozen model outputs changed: {label}")
            write_json(output / f"p{pair:02d}.pair.json", {"order": order, "medians_ns": medians})
            print(f"{probe['stamp']()} COMPLETE {pair}/{PAIRS}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    run(args.output.resolve(), args.baseline.resolve())
