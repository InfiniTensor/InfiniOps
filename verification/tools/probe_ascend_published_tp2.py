#!/usr/bin/env python3
"""Run the locked public model or isolate its InfiniCCL transport on Ascend."""

import argparse
import ctypes
import json
from pathlib import Path
import re
import sys

import benchmark_lm as benchmark
from probe_metax_lm_checkpoint import mapped_paths, verify_import
from probe_metax_published_lm import run as run_published, verify_ascend_device


def require(condition, message):
    if not condition:
        raise ValueError(message)


def transport(args, devices):
    sys.path.insert(0, str(args.site))
    import _infinilm as lm

    require(Path(lm.__file__).resolve().parent == args.site.resolve(), "Unexpected _infinilm module")
    libraries = verify_import(args.site)
    expected = json.loads(args.ascend_libraries_lock.read_text(encoding="utf-8"))
    require(libraries == expected, "Ascend mapped libraries differ from the fixed wheel")
    mpi_paths = [path for path in mapped_paths() if re.match(r"^libmpi\.so(?:\.|$)", path.name)]
    require(len(mpi_paths) == 1, f"Expected one mapped MPI library, found {mpi_paths}")
    mpi_path = mpi_paths[0]
    mpi = ctypes.CDLL(str(mpi_path), mode=ctypes.RTLD_LOCAL)
    initialized = mpi.MPI_Initialized
    initialized.argtypes = (ctypes.POINTER(ctypes.c_int),)
    initialized.restype = ctypes.c_int
    flag = ctypes.c_int(-1)
    require(initialized(ctypes.byref(flag)) == 0 and flag.value in (0, 1), "MPI_Initialized failed")

    ccl = ctypes.CDLL(str(args.site / "infinilm/_lib/libinfiniccl.so"), mode=ctypes.RTLD_LOCAL)
    init = ccl.infinicclCommInitAll
    init.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.POINTER(ctypes.c_int))
    init.restype = ctypes.c_int
    print("TRANSPORT_INPUTS " + json.dumps({
        "libraries": libraries, "mpi_path": str(mpi_path), "mpi_sha256": benchmark.sha256_file(mpi_path),
        "mpi_initialized": bool(flag.value), "devices": devices,
    }), flush=True)
    print("CCL_COMM_INIT_ALL", devices, flush=True)
    communicators = (ctypes.c_void_p * len(devices))()
    status = init(communicators, len(devices), (ctypes.c_int * len(devices))(*devices))
    print("CCL_RETURNED", status, [value is not None for value in communicators], flush=True)
    if status == 0:
        destroy = ccl.infinicclCommDestroy
        destroy.argtypes = (ctypes.c_void_p,)
        destroy.restype = ctypes.c_int
        for communicator in set(communicators) - {None}:
            require(destroy(communicator) == 0, "Communicator teardown failed")


def run(args):
    verify_ascend_device(args.gpu, args.ascend_pci_bdf)
    devices = [args.gpu]
    if args.peer is not None:
        verify_ascend_device(args.peer, args.peer_pci_bdf)
        devices.append(args.peer)
    print("TP_DEVICES_ADMITTED", devices, flush=True)
    if args.mode == "transport":
        transport(args, devices)
    else:
        # The shared runner checks the actual loaded DSOs, publisher model lock,
        # full BF16 logits, greedy results and eager execution if construction succeeds.
        args.device = "ascend"
        args.tp_peer_gpu = devices[1:]
        args.graph = False
        args.extended_context = False
        args.screen_requests = 0
        run_published(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", required=True, type=Path)
    parser.add_argument("--ascend-libraries-lock", required=True, type=Path)
    parser.add_argument("--mode", choices=("model", "transport"), required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--ascend-pci-bdf", required=True)
    parser.add_argument("--peer", type=int)
    parser.add_argument("--peer-pci-bdf")
    args = parser.parse_args()
    if (args.peer is None) != (args.peer_pci_bdf is None) or args.peer == args.gpu:
        parser.error("peer index and PCI address must be specified together and identify a different device")
    if args.mode == "transport" and args.peer is None:
        parser.error("the isolated transport check requires two different devices")
    if args.mode == "model" and (args.model is None or args.lock is None):
        parser.error("model mode requires a publisher checkpoint and lock")
    run(args)
