"""Run the frozen InfiniTensor/Ascend ATen profile in its original host runtime."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys


def verify_loaded(libraries):
    mapped = {Path(fields[5]).resolve() for line in Path("/proc/self/maps").read_text().splitlines()
              if len(fields := line.split(maxsplit=5)) == 6 and fields[5].startswith("/")}
    result = {}
    for name in libraries:
        expected = Path(name).resolve(strict=True)
        matches = {path for path in mapped if path.name == expected.name}
        if matches != {expected}:
            raise RuntimeError(f"expected {expected}, loaded {matches}")
        result[expected.name] = hashlib.sha256(expected.read_bytes()).hexdigest()
    print(json.dumps(result, sort_keys=True), flush=True)


def main(module, ops, rt):
    # Require an explicitly isolated physical device before initializing CANN.
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    if not visible.isdecimal():
        raise RuntimeError("select one idle physical device with ASCEND_RT_VISIBLE_DEVICES")
    import backend  # noqa: F401  # Same load order as the pinned InfiniTensor consumer.
    import torch
    import torch_npu  # noqa: F401

    torch.npu.init()
    if torch.npu.device_count() != 1:
        raise RuntimeError("expected exactly one visible device")
    torch.npu.set_device(0)
    probe = ctypes.CDLL(module)
    entry = probe.runcase
    entry.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    entry.restype = ctypes.c_int
    verify_loaded([ops, rt])
    args = (ctypes.c_char_p * 3)(b"protocol", b"0", None)
    return entry(2, args)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
