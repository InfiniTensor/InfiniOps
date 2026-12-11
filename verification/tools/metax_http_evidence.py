"""MetaX-specific admission and runtime evidence for the shared HTTP worker."""

import ctypes
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import zipfile

from validate_lm_async_service import read, require, write


SERVICE_FIELDS = {
    "device", "dtype", "cache_type", "max_batch_size", "max_tokens", "num_blocks",
    "block_size", "enable_graph", "attn_backend", "weight_load_mode", "ignore_eos",
    "enable_prefix_caching",
}
EAGER_REPORT = {
    "mode": "eager", "device_graph_segments": 0, "host_segments": 0, "operator_count": 0,
    "fallback_reason": "graphs_disabled",
}


def service_arguments(job):
    values = job["service"]
    require(set(values) == SERVICE_FIELDS and values["device"] == "metax"
            and values["enable_graph"] is False, "MetaX HTTP requires an explicit eager service configuration")
    return values


def checked_path(benchmark, path, digest):
    path = Path(path).resolve(strict=True)
    require(benchmark.sha256_file(path) == digest, f"Changed MetaX input: {path}")
    return path


def environment(job, benchmark):
    lock = checked_path(benchmark, job["runtime"]["environment_lock"], job["environment_lock_sha256"])
    runtime = read(lock)
    checked_path(benchmark, job["python"], runtime["python_sha256"])
    require(sorted(os.sched_getaffinity(0)) == job["runtime"]["cpu_affinity"],
            "MetaX worker affinity differs from the locked configuration")
    return runtime


def verify_wheel_archive(job, benchmark):
    path = checked_path(benchmark, job["wheel"], job["wheel_sha256"])
    with zipfile.ZipFile(path) as archive:
        files = {entry.filename: hashlib.sha256(archive.read(entry)).hexdigest()
                 for entry in archive.infolist() if not entry.is_dir()}
    require(job["manifest"]["files"] == files and job["manifest"]["pip_installed"] is True,
            "Installed MetaX wheel manifest does not match the frozen archive")


def validate_reservation(job, benchmark):
    if job["measurement_kind"] == "smoke":
        require("formal_run" not in job and "reservation" not in job,
                "A MetaX smoke run cannot carry formal collection metadata")
        return
    require(job["measurement_kind"] == "formal" and "formal_run" in job, "Unknown MetaX collection kind")
    reservation = job["reservation"]
    require(reservation["scope"] == "exclusive_device_window" and reservation["device"] == job["gpu_identity"]
            and reservation["start_unix_ns"] <= time.time_ns() <= reservation["end_unix_ns"],
            "MetaX workload lacks a current exclusive device reservation")
    checked_path(benchmark, reservation["evidence_path"], reservation["evidence_sha256"])


def verify_device(job, runtime, benchmark):
    import torch

    checked_path(benchmark, sys.executable, runtime["python_sha256"])
    require(torch.__version__ == runtime["torch_version"] and torch._C._GLIBCXX_USE_CXX11_ABI,
            "Wrong MetaX interpreter or Torch ABI")
    torch.set_num_threads(1)
    maca = next(item for item in runtime["libraries"] if item["role"] == "maca")
    library = ctypes.CDLL(str(checked_path(benchmark, maca["path"], maca["sha256"])))
    query = library.mcDeviceGetPCIBusId
    query.argtypes = (ctypes.c_char_p, ctypes.c_int, ctypes.c_int)
    query.restype = ctypes.c_int
    address = ctypes.create_string_buffer(64)
    physical = job["gpu_identity"]
    require(physical["index"] == 0 and query(address, len(address), 0) == 0
            and address.value.decode() == physical["pci"] and torch.cuda.get_device_name(0) == physical["name"],
            "MetaX logical device zero has a different physical identity")
    torch.cuda.set_device(0)


def loaded_identity(wheel, manifest, runtime, benchmark):
    from probe_metax_lm_checkpoint import mapped_paths, verify_import

    project = {}
    for name, digest in verify_import(wheel).items():
        relative = "infinilm/_lib/" + name
        require(manifest["native_files"][relative] == digest, "MetaX wheel mapping differs from manifest")
        project[relative] = {"path": str((wheel / relative).resolve()), "sha256": digest}
    paths = mapped_paths()
    vendor = {}
    for spec in runtime["libraries"]:
        expected = checked_path(benchmark, spec["path"], spec["sha256"])
        require({p for p in paths if p.name == expected.name} == {expected}, "Wrong MetaX runtime mapping")
        vendor[str(expected)] = spec["sha256"]
    return {"project": project, "system_runtime_identity": vendor}


def capture_initial_mode(server, directory):
    """Collect two native forwards before measurement and restore the original method."""
    from infinilm.infer_engine import InferEngine

    base = InferEngine.__base__
    original = base.forward
    reports = []

    def first_request(engine, *args, **kwargs):
        result = original(engine, *args, **kwargs)
        reports.append(dict(result.execution_report))
        if len(reports) == 2:
            base.forward = original
            require(base.forward is original and server.engine.config.enable_graph is False
                    and server.engine.engine.model_runner.model_engine is engine,
                    "MetaX initial execution witness came from an unexpected engine")
            require(all(row == EAGER_REPORT for row in reports), "Unexpected native MetaX execution mode")
            write(directory / "initial-execution.json", {"native_reports": reports, "method_restored": True})
        return result

    base.forward = first_request


def validate_device_report(raw, identity, pid):
    index = identity["index"]
    name, pci = re.escape(identity["name"]), re.escape(identity["pci"])
    row = re.search(rf"^\|\s*{index}\s+{name}\s*\|\s*{index}\s+\S+\s*\|\s*{pci}\s*\|([^|]+)\|",
                    raw, re.MULTILINE)
    require(row is not None and "Process:" in raw, "Unexpected MetaX SMI device identity or process table")
    processes = re.findall(r"^\|\s*(\d+)\s+(\d+)\s+", raw.split("Process:", 1)[1], re.MULTILINE)
    if pid is None:
        require(not processes and "no process found" in raw and re.fullmatch(r"\s*0%\s+Disabled\s*", row[1]),
                "MetaX device is in use")
    else:
        require(processes == [(str(index), str(pid))], "MetaX measured server is not the sole device owner")


def observe_device(job, runtime, benchmark, pid, phase):
    smi = checked_path(benchmark, runtime["device_query"]["path"], runtime["device_query"]["sha256"])
    command = [str(smi), "-i", str(job["gpu_identity"]["index"])]
    started = time.time_ns()
    result = subprocess.run(command, timeout=20, check=True, capture_output=True, text=True)
    validate_device_report(result.stdout, job["gpu_identity"], pid)
    return {"status": "OBSERVED", "phase": phase, "identity": job["gpu_identity"],
            "allowed_pid": pid, "commands": [{"argv": command, "stdout": result.stdout,
                                               "stderr": result.stderr, "started_unix_ns": started}]}


def verify_loopback(pid, port):
    process = Path("/proc") / str(pid)
    sockets = set()
    for fd in (process / "fd").iterdir():
        try:
            link = os.readlink(fd)
        except FileNotFoundError:
            continue
        if link.startswith("socket:["):
            sockets.add(link[8:-1])
    listeners = []
    for table in ("tcp", "tcp6"):
        for line in (process / "net" / table).read_text().splitlines()[1:]:
            row = line.split()
            if row[3] == "0A" and row[9] in sockets:
                listeners.append(row[1])
    require(listeners == [f"0100007F:{port:04X}"], f"Unexpected MetaX server listener: {listeners}")
    return listeners
