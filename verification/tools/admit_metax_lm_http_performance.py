#!/usr/bin/env python3
"""Check a frozen MetaX HTTP workload using fresh, old-wheel-only processes.

Run with the frozen CP310 interpreter and --job JOB --sha256 DIGEST.
Keep the existing cooperative GPU locks held by the caller throughout.
The reports establish admission and output repeatability, not formal A/A.
"""

import argparse
import ctypes
import hashlib
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import zipfile

import benchmark_lm as benchmark
from benchmark_lm import sha256_file, tree_manifest
from benchmark_lm_http import read, require, routes, run_requests, wait_for_socket, write
from probe_metax_lm_checkpoint import verify_import
from validate_lm_moe_ep import model_identity


def verify_file(spec):
    path = Path(spec["path"]).resolve(strict=True)
    require(sha256_file(path) == spec["sha256"], f"Frozen input changed: {path}")
    return path


def install_wheel(job, location):
    artifact = job["baseline"]
    wheel = verify_file(artifact["wheel"])
    target = location / "wheel"
    with (location / "install.log").open("x") as log:
        subprocess.run([sys.executable, "-I", "-B", "-m", "pip", "--isolated", "install",
                        "--no-index", "--no-deps", "--no-compile", "--target", str(target), str(wheel)],
                       check=True, timeout=180, stdout=log, stderr=subprocess.STDOUT)
    with zipfile.ZipFile(wheel) as archive:
        return {"files": {entry.filename: hashlib.sha256(archive.read(entry)).hexdigest()
                          for entry in archive.infolist() if not entry.is_dir()}, "pip_installed": True}


def server(job, output):
    import torch

    require(torch.__version__ == job["runtime"]["torch_version"]
            and torch._C._GLIBCXX_USE_CXX11_ABI, "Unexpected MetaX Torch ABI")
    torch.set_num_threads(1)
    runtime = verify_file(job["runtime"]["maca"])
    maca = ctypes.CDLL(str(runtime))
    query_pci = maca.mcDeviceGetPCIBusId
    query_pci.argtypes = (ctypes.c_char_p, ctypes.c_int, ctypes.c_int)
    query_pci.restype = ctypes.c_int
    pci = ctypes.create_string_buffer(64)
    require(query_pci(pci, len(pci), 0) == 0 and pci.value.decode() == job["pci"]
            and torch.cuda.get_device_name(0) == "MetaX C500", "Wrong logical device zero")
    torch.cuda.set_device(0)

    overlay_path = verify_file(job["overlay"])
    overlay = read(overlay_path)
    overlay_site = overlay_path.parent / "site"
    require(overlay["status"] == "LOCKED_METAX_CP310_HTTP_OVERLAY_READY"
            and tree_manifest(overlay_site) == overlay["files"], "Unexpected HTTP overlay")
    site = output / "wheel"
    benchmark.verify_wheel_tree(site, read(output / "wheel-files.json"))
    sys.path[:0] = [str(site), str(overlay_site)]
    import fastapi
    import uvicorn
    from infinilm.server.inference_server import InferenceServer

    require(all(Path(dep.__file__).is_relative_to(overlay_site) for dep in (fastapi, uvicorn)),
            "HTTP dependency loaded outside isolated overlay")
    flash = verify_file(job["runtime"]["flash"])
    libraries = (runtime, flash, *(verify_file(spec) for spec in job["runtime"]["vendor_dependencies"]))

    def loaded():
        project = verify_import(site)
        require(project == job["baseline"]["native"], "Unexpected old-wheel native libraries")
        mappings = {Path(line.split(maxsplit=5)[-1]).resolve()
                    for line in Path("/proc/self/maps").read_text().splitlines()
                    if len(line.split(maxsplit=5)) == 6 and line.split(maxsplit=5)[-1].startswith("/")}
        require(all({p for p in mappings if p.name == lib.name} == {lib} for lib in libraries),
                "Missing or ambiguous vendor runtime dependency")
        return {"project": project, "vendor": {str(lib): sha256_file(lib) for lib in libraries}}

    identity = {
        "pid": os.getpid(), "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "start_ticks": int(Path("/proc/self/stat").read_text().split(") ", 1)[1].split()[19]),
        "cpu_affinity": sorted(os.sched_getaffinity(0)), "pci": pci.value.decode(), "native": loaded(),
        "overlay_sha256": job["overlay"]["sha256"],
    }
    require(identity["cpu_affinity"] == job["cpu_affinity"], "CPU affinity changed")
    model = Path(job["model"])
    require(model_identity(model, verify_file(job["model_lock"]), benchmark) == job["model_manifest_sha256"],
            "Unexpected frozen checkpoint")
    original = InferenceServer(
        model_path=str(model), device="metax", dtype="bfloat16", host="127.0.0.1", port=0,
        cache_type="paged", max_batch_size=3, max_tokens=128, num_blocks=8, block_size=256,
        enable_graph=False, attn_backend="paged-attn", weight_load_mode="sync", ignore_eos=True,
        enable_prefix_caching=False,
    )
    write(output / "server-identity.json", identity)
    try:
        original.start()
    except KeyboardInterrupt:
        pass
    require(loaded() == identity["native"], "Runtime dependency changed during service")


def loopback_socket(pid, port):
    process = Path("/proc") / str(pid)
    sockets = set()
    for fd in (process / "fd").iterdir():
        try:
            target = os.readlink(fd)
        except FileNotFoundError:
            continue
        if target.startswith("socket:["):
            sockets.add(target[8:-1])
    listeners = []
    for table in ("tcp", "tcp6"):
        for line in (process / "net" / table).read_text().splitlines()[1:]:
            row = line.split()
            if row[3] == "0A" and row[9] in sockets:
                listeners.append(row[1])
    require(listeners == [f"0100007F:{port:04X}"], f"Unexpected server listener: {listeners}")
    return listeners


def snapshot(job, output, label, expected_pid=None):
    raw = subprocess.run([job["mx_smi"], "-i", "0"], timeout=20, check=True,
                         text=True, stdout=subprocess.PIPE).stdout
    (output / f"{label}.mx-smi.log").write_text(raw, encoding="utf-8")
    require(job["pci"] in raw, "Wrong GPU in MX-SMI")
    active = [int(value) for value in re.findall(r"^\|\s*0\s+(\d+)\s+", raw, re.MULTILINE)]
    if expected_pid is None:
        require(not active and "no process found" in raw
                and re.search(rf"{re.escape(job['pci'])}\s*\|\s*0%\s+Disabled", raw), "GPU is not idle")
    else:
        require(active == [expected_pid], f"GPU ownership differs: {active}")


def run(job, job_path, digest, output):
    output.mkdir()
    write(output / "wheel-files.json", install_wheel(job, output))
    clean = {key: str(output) for key in ("HOME", "TMPDIR")}
    clean.update(PATH="/usr/bin:/bin", LANG="C.UTF-8", OMP_NUM_THREADS="1",
                 HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                 PYTHONNOUSERSITE="1", PYTHONPATH=os.pathsep.join(job["runtime"]["python_paths"]),
                 LD_LIBRARY_PATH=os.pathsep.join([str(output / "wheel/infinilm/_lib"),
                                                  *job["runtime"]["library_paths"]]))
    argv = [sys.executable, "-B", str(Path(__file__).resolve()), "--job", str(job_path),
            "--sha256", digest, "--server", str(output)]
    snapshot(job, output, "admission-first")
    time.sleep(2)
    snapshot(job, output, "admission-second")
    log = output / "server.log"
    with log.open("x") as stream, subprocess.Popen(argv, env=clean, cwd=output, stdout=stream,
                                                   stderr=subprocess.STDOUT) as child:
        try:
            port = wait_for_socket(child, log)
            listeners = loopback_socket(child.pid, port)
            identity = read(output / "server-identity.json")
            require(identity["pid"] == child.pid, "Wrong server process")
            snapshot(job, output, "before-http", child.pid)
            model = Path(job["model"]).name
            route_checks = routes(port, model)
            measured = run_requests(port, model, job["workload"])
            require(measured["nonstreaming"]["prompt_tokens"] == job["prompt_tokens"],
                    "Rendered prompt token count changed")
            snapshot(job, output, "after-http", child.pid)
        finally:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
            try:
                code = child.wait(timeout=60)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
                raise
            (output / "server.exit").write_text(f"{code}\n")
    require(code == 0, "Original server did not close cleanly")
    snapshot(job, output, "released")
    write(output / "report.json", {
        "status": "METAX_HTTP_INPUT_ADMISSION_COMPLETE", "job_sha256": digest,
        "formal_performance_sample": False, "identity": identity, "listeners": listeners,
        "routes": route_checks, **measured,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--server", type=Path)
    args = parser.parse_args()
    job_path = args.job.resolve(strict=True)
    require(sha256_file(job_path) == args.sha256, "Job differs from frozen input")
    job = read(job_path)
    require(job["kind"] == "old-only-http-input-admission" and len(job["workload"]["cases"]) == 3
            and shutil.which(job["mx_smi"]), "Invalid MetaX HTTP admission job")
    for record in job["toolchain"]:
        verify_file(record)
    if args.server:
        server(job, args.server.resolve(strict=True))
    else:
        run(job, job_path, args.sha256, args.output.resolve())


if __name__ == "__main__":
    main()
