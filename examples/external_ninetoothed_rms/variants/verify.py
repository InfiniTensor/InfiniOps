"""Verify a sealed RMS bundle without importing either build toolchain."""
import hashlib
import json
from pathlib import Path
import sys


if __name__ == "__main__":
    header, manifest, lock = sys.argv[1:]
    data = Path(manifest).read_bytes()
    if hashlib.sha256(data).hexdigest() != lock:
        raise SystemExit("NineToothed manifest does not match the reviewed lock")
    if hashlib.sha256(Path(header).read_bytes()).hexdigest() != json.loads(data)["header"]:
        raise SystemExit("NineToothed bundle header does not match the reviewed manifest")
