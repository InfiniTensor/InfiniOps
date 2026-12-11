#!/usr/bin/env python3
"""Observe native context identity and BLAS stream binding in an isolated SDK."""

import argparse
from contextlib import contextmanager
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import re


POINTER = C.c_void_p
INT = C.c_int
UINT = C.c_uint
P = C.POINTER
SYMBOLS = {
    "driver": {
        "cuInit": (UINT,),
        "cuDeviceGet": (P(INT), INT),
        "cuDeviceGetPCIBusId": (C.c_char_p, INT, INT),
        "cuDevicePrimaryCtxRetain": (P(POINTER), INT),
        "cuDevicePrimaryCtxRelease_v2": (INT,),
        "cuCtxCreate_v2": (P(POINTER), UINT, INT),
        "cuCtxDestroy_v2": (POINTER,),
        "cuCtxPushCurrent_v2": (POINTER,),
        "cuCtxPopCurrent_v2": (P(POINTER),),
        "cuCtxGetCurrent": (P(POINTER),),
        "cuCtxGetId": (POINTER, P(C.c_ulonglong)),
        "cuStreamGetCtx": (POINTER, P(POINTER)),
    },
    "runtime": {
        "cudaGetDevice": (P(INT),),
        "cudaStreamCreateWithFlags": (P(POINTER), UINT),
        "cudaStreamDestroy": (POINTER,),
    },
    "blas": {
        "cublasCreate_v2": (P(POINTER),),
        "cublasDestroy_v2": (POINTER,),
        "cublasSetStream_v2": (POINTER, POINTER),
        "cublasGetStream_v2": (POINTER, P(POINTER)),
    },
}
LIBNAMES = {"driver": "libcuda", "runtime": "libcudart", "blas": "libcublas"}


class DlInfo(C.Structure):
    _fields_ = [("filename", C.c_char_p), ("base", POINTER),
                ("symbol", C.c_char_p), ("address", POINTER)]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def checked(function, *args):
    code = function(*args)
    require(code == 0, f"{function.__name__} failed with status {code}")


def pinned_library(entry, label):
    path = Path(entry["path"])
    require(path.is_absolute(), f"{label} requires an absolute shared library path")
    path = path.resolve(strict=True)
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    digest = hasher.hexdigest()
    require(digest == entry["sha256"], f"Locked {label} hash changed")
    return {"path": str(path), "sha256": digest}


def symbol_locator():
    # Older glibc releases keep dladdr in libdl.
    locator = getattr(C.CDLL(None), "dladdr", None)
    if locator is None:
        locator = C.CDLL("libdl.so.2").dladdr
    locator.argtypes = (POINTER, P(DlInfo))
    locator.restype = INT
    return locator


def symbol_provider(locator, function):
    info = DlInfo()
    found = locator(C.cast(function, POINTER), C.byref(info))
    require(found != 0 and info.filename, f"Cannot resolve native provider for {function.__name__}")
    return str(Path(os.fsdecode(info.filename)).resolve(strict=True))


def load_libraries(lock):
    entries = json.loads(lock.read_bytes())
    require(entries.keys() == SYMBOLS.keys(), "Expected driver, runtime and BLAS locks")
    dlls = {}
    missing = {}
    selected = {}
    resolved_providers = {}
    unpinned_providers = {}
    locator = symbol_locator()
    for role, signatures in SYMBOLS.items():
        entry = entries[role]
        record = pinned_library(entry, role)
        overrides = entry.get("symbol_providers", {})
        require(isinstance(overrides, dict) and overrides.keys() <= signatures.keys(),
                f"{role} contains unknown symbol providers")
        if overrides:
            record["symbol_providers"] = {
                name: pinned_library(owner, f"{role}/{name}") for name, owner in overrides.items()
            }
        selected[role] = record
        # DTK cuBLAS resolves runtime calls without a direct libcudart ELF dependency.
        # Make the hash-verified runtime visible inside this standalone probe process.
        mode = C.RTLD_GLOBAL if role == "runtime" else C.RTLD_LOCAL
        library = C.CDLL(record["path"], mode=mode)
        dlls[role] = library
        missing[role] = []
        resolved_providers[role] = {}
        unpinned_providers[role] = {}
        for name, signature in signatures.items():
            function = getattr(library, name, None)
            if function is None:
                missing[role].append(name)
            else:
                function.argtypes = signature
                function.restype = INT
                owner = symbol_provider(locator, function)
                resolved_providers[role][name] = owner
                expected = record.get("symbol_providers", {}).get(name, record)["path"]
                if owner != expected:
                    unpinned_providers[role][name] = {"expected": expected, "actual": owner}
    return dlls, selected, missing, resolved_providers, unpinned_providers


def verify_loaded(selected):
    mapped = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(None, 5)
        if len(fields) == 6 and fields[5].startswith("/"):
            mapped.add(Path(fields[5]).resolve())
    for role, record in selected.items():
        expected = Path(record["path"])
        # DTK may resolve a CUDA-compatible SONAME to a vendor-named file.
        # Require the exact pinned file and reject another conventional family mapping.
        allowed = {expected, *(Path(owner["path"]) for owner in record.get("symbol_providers", {}).values())}
        conflicting = {str(p) for p in mapped if p not in allowed
                       and re.fullmatch(fr"{LIBNAMES[role]}\.so(?:\.\d+)*", p.name)}
        require(expected in mapped and not conflicting,
                f"{role} mappings differ from the lock: {sorted(conflicting)}")


@contextmanager
def current(driver, context):
    checked(driver.cuCtxPushCurrent_v2, context)
    try:
        active = POINTER()
        checked(driver.cuCtxGetCurrent, C.byref(active))
        require(active.value == context.value, "Context push selected another owner")
        yield
    finally:
        popped = POINTER()
        checked(driver.cuCtxPopCurrent_v2, C.byref(popped))
        require(popped.value == context.value, "Context pop removed another owner")


@contextmanager
def lane(driver, runtime, blas, context, ordinal):
    stream, handle = POINTER(), POINTER()
    try:
        with current(driver, context):
            observed_device = INT(-1)
            checked(runtime.cudaGetDevice, C.byref(observed_device))
            require(observed_device.value == ordinal, "Runtime selected another device")
            checked(runtime.cudaStreamCreateWithFlags, C.byref(stream), 1)
            checked(blas.cublasCreate_v2, C.byref(handle))
            checked(blas.cublasSetStream_v2, handle, stream)
            observed = POINTER()
            checked(blas.cublasGetStream_v2, handle, C.byref(observed))
            require(observed.value == stream.value, "BLAS did not retain its stream binding")
        yield stream
    finally:
        if stream or handle:
            with current(driver, context):
                try:
                    if handle:
                        checked(blas.cublasDestroy_v2, handle)
                finally:
                    if stream:
                        checked(runtime.cudaStreamDestroy, stream)


def inspect_contexts(dlls, ordinal, bdf):
    driver, runtime, blas = (dlls[k] for k in ("driver", "runtime", "blas"))
    checked(driver.cuInit, 0)
    device = INT()
    address = C.create_string_buffer(32)
    checked(driver.cuDeviceGet, C.byref(device), ordinal)
    checked(driver.cuDeviceGetPCIBusId, address, len(address), device)
    require(address.value.decode().lower() == bdf.lower(), "Selected DTK device has another PCI address")
    primary, secondary, original = POINTER(), POINTER(), POINTER()
    checked(driver.cuCtxGetCurrent, C.byref(original))
    checked(driver.cuDevicePrimaryCtxRetain, C.byref(primary), device)
    try:
        checked(driver.cuCtxCreate_v2, C.byref(secondary), 0, device)
        require(primary and secondary and primary.value != secondary.value,
                "Driver did not create two distinct contexts on the device")
        popped = POINTER()
        checked(driver.cuCtxPopCurrent_v2, C.byref(popped))
        require(popped.value == secondary.value, "Context creation did not select its new owner")
        ids = [C.c_ulonglong(), C.c_ulonglong()]
        for context, identifier in zip((primary, secondary), ids, strict=True):
            checked(driver.cuCtxGetId, context, C.byref(identifier))
        require(ids[0].value != ids[1].value, "Context IDs did not distinguish two owners")
        with lane(driver, runtime, blas, primary, ordinal) as first, lane(
                driver, runtime, blas, secondary, ordinal) as second:
            for context, own, foreign_context, foreign in (
                    (primary, first, secondary, second), (secondary, second, primary, first)):
                with current(driver, context):
                    owner = POINTER()
                    checked(driver.cuStreamGetCtx, own, C.byref(owner))
                    require(owner.value == context.value, "Runtime-created stream has another owner")
                    owner = POINTER()
                    code = driver.cuStreamGetCtx(foreign, C.byref(owner))
                    require(code != 0 or owner.value == foreign_context.value,
                            "Foreign stream was attributed to the wrong context")
    finally:
        try:
            if secondary:
                checked(driver.cuCtxDestroy_v2, secondary)
        finally:
            checked(driver.cuDevicePrimaryCtxRelease_v2, device)
    restored = POINTER()
    checked(driver.cuCtxGetCurrent, C.byref(restored))
    require(restored.value == original.value, "The caller's native context changed")
    return {"device_ordinal": ordinal, "pci_bdf": bdf, "distinct_context_ids": True,
            "foreign_stream_excluded": True, "blas_stream_bindings": 2}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--libraries-lock", type=Path, required=True)
    parser.add_argument("--ordinal", type=int)
    parser.add_argument("--pci-bdf")
    args = parser.parse_args()
    if (args.ordinal is None) != (args.pci_bdf is None) or (
            args.ordinal is not None and args.ordinal < 0):
        parser.error("supply a nonnegative ordinal and its PCI address together")
    dlls, selected, missing, providers, unpinned = load_libraries(args.libraries_lock)
    verify_loaded(selected)
    report = {"status": "SYMBOLS_INSPECTED", "libraries": selected, "missing_symbols": missing,
              "symbol_providers": providers, "unpinned_symbol_providers": unpinned}
    if args.ordinal is not None:
        require(not any(unpinned.values()), f"DTK symbols resolved from unpinned providers: {unpinned}")
        require(not any(missing.values()), "DTK does not expose the context APIs under test")
        report.update(inspect_contexts(dlls, args.ordinal, args.pci_bdf))
        verify_loaded(selected)
        report["status"] = "SAME_DEVICE_CONTEXTS_DISTINGUISHED"
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
