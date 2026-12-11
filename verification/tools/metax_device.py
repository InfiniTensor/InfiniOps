"""Physical device ownership checks for MetaX verification workers."""

import os
import re
import subprocess


def verify_worker_placement(index):
    """Require the current model process to own only the admitted device."""
    result = subprocess.run(["mx-smi"], text=True, capture_output=True, check=True, timeout=15)
    _, separator, processes = result.stdout.partition("Process:")
    if not separator:
        raise ValueError("MetaX device process table is missing")
    owners = re.findall(r"^\|\s*(\d+)\s+(\d+)\s+", processes, re.MULTILINE)
    pid = os.getpid()
    devices = sorted({int(device) for device, owner in owners if int(owner) == pid})
    if devices != [index]:
        raise ValueError(f"MetaX model process owns devices {devices}, expected only {index}")
    return {"pid": pid, "visible_ordinal": index}
