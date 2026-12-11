#!/usr/bin/env python3
"""Observe Linux scheduling and PCIe state alongside a fixed old LM wheel."""

import argparse
from functools import partial
import json
import os
from pathlib import Path
import resource
from time import monotonic_ns
from types import SimpleNamespace

import probe_metax_published_lm as metax
from probe_metax_old_wheel_environment import measure_thread


def read_optional(path):
    try:
        return path.read_text(encoding="utf-8").strip()
    except (FileNotFoundError, PermissionError):
        return None


class EnvironmentObserver:
    def __init__(self, pci_bdf, cadence, repeats):
        self.cadence = cadence
        self.repeats = repeats
        device = (Path("/sys/bus/pci/devices") / pci_bdf).resolve(strict=True)
        self.pci = [path for path in (device, *device.parents)
                    if (path / "current_link_speed").is_file()]
        if not self.pci or self.pci[0] != device:
            raise ValueError("No PCIe link state for the admitted device")

    def __call__(self, workload, completed):
        if completed % self.cadence and completed != self.repeats:
            return
        begin = monotonic_ns()
        threads = {}
        for path in Path("/proc/self/task").iterdir():
            try:
                threads[path.name] = measure_thread(path)
            except FileNotFoundError:
                continue
        usage = resource.getrusage(resource.RUSAGE_SELF)
        cpus = sorted(os.sched_getaffinity(0))
        record = {
            "workload": workload,
            "completed_steady_requests": completed,
            "begin_monotonic_ns": begin,
            "cpu_affinity": cpus,
            "thread_scheduling": threads,
            "cpu_pressure": read_optional(Path("/proc/pressure/cpu")),
            "cpu_frequencies_khz": {
                str(cpu): read_optional(
                    Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq")
                ) for cpu in cpus
            },
            "process_usage": {
                "user_seconds": usage.ru_utime,
                "system_seconds": usage.ru_stime,
                "major_faults": usage.ru_majflt,
                "voluntary_switches": usage.ru_nvcsw,
                "involuntary_switches": usage.ru_nivcsw,
            },
            "pci_links": {
                path.name: {
                    name: read_optional(path / name)
                    for name in ("current_link_speed", "current_link_width",
                                 "aer_dev_correctable", "aer_dev_nonfatal")
                } for path in self.pci
            },
        }
        record["end_monotonic_ns"] = monotonic_ns()
        print("LM_LATENCY_ENVIRONMENT " + json.dumps(record, separators=(",", ":")), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("ascend", "metax"), required=True)
    for name in ("plan", "site", "model", "lock"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cadence", type=int, default=10)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_bytes())
    repeats = plan["timed_requests"]
    if not 1 <= args.cadence <= repeats:
        parser.error("cadence must be within the number of steady requests")

    if args.device == "ascend":
        import probe_ascend_published_performance as worker

        pci_bdf = plan["device"]["pci_bdf"]
        args.artifact = "baseline"
    else:
        worker = metax
        pci_bdf = plan["pci_bdf"]
        if sorted(os.sched_getaffinity(0)) != plan["worker_cpu_list"]:
            raise ValueError("Worker CPU affinity differs from the frozen plan")
        verify_import = metax.verify_import

        def verify_old(site):
            libraries = verify_import(site)
            if libraries != plan["old_libraries"]:
                raise ValueError("Loaded libraries differ from the fixed old wheel")
            if metax.benchmark.sha256_file(args.lock) != plan["model_lock_sha256"]:
                raise ValueError("Model lock differs from the frozen plan")
            return libraries

        metax.verify_import = verify_old
        metax.WORKLOADS = (tuple(plan["workload"]),)
        args = SimpleNamespace(**vars(args), gpu=plan["gpu"], graph=False, tp_peer_gpu=[],
                               extended_context=False, screen_requests=repeats)
    observer = EnvironmentObserver(pci_bdf, args.cadence, repeats)
    worker.screen_latency = partial(metax.screen_latency, observe=observer)
    worker.run(args)


if __name__ == "__main__":
    main()
