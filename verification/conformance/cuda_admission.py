"""Check the selected CUDA driver in a fresh process before GPU validation."""

import json
import os
import re
import subprocess
import sys


_PROBE = """
import ctypes
import json

driver = ctypes.CDLL("libcuda.so.1")
init = driver.cuInit(0)
count = ctypes.c_int(0)
enumeration = driver.cuDeviceGetCount(ctypes.byref(count)) if init == 0 else None
print(json.dumps({"cu_init": init, "enumeration": enumeration, "device_count": count.value}))
"""


def probe_cuda(devices):
    """Return driver readiness for the requested set, without creating a context."""
    devices = tuple(devices)
    if (not devices or len(set(devices)) != len(devices) or
            any(re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", d)
                is None for d in devices)):
        raise ValueError("Pass distinct, complete GPU UUIDs from the idle-device query")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(devices)}
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", _PROBE],
        env=env, capture_output=True, text=True, check=False, timeout=20,
    )
    evidence = {"devices": list(devices), "returncode": result.returncode}
    if result.returncode:
        return {**evidence, "status": "CUDA_PROBE_FAILED", "stderr": result.stderr.strip()}
    data = json.loads(result.stdout)
    if (not isinstance(data, dict) or set(data) != {"cu_init", "enumeration", "device_count"}
            or type(data["cu_init"]) is not int or type(data["device_count"]) is not int
            or (data["cu_init"] == 0 and type(data["enumeration"]) is not int)
            or (data["cu_init"] != 0 and data["enumeration"] is not None)):
        raise ValueError("Malformed CUDA driver probe output")
    if data["cu_init"] == 0 and data["enumeration"] == 0 and data["device_count"] == len(devices):
        status = "CUDA_READY"
    else:
        status = "CUDA_NOT_READY"
    return {**evidence, **data, "status": status}
