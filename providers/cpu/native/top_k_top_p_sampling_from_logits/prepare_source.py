"""Verify the frozen CPU sampling reference and materialize private support headers."""

import hashlib
import json
from pathlib import Path
import sys


def check_path(path):
    if any(p.is_symlink() or getattr(p, "is_junction", lambda: False)()
           for p in (path, *path.parents)):
        raise ValueError(f"linked input or output: {path}")


def write_if_changed(path, value):
    check_path(path)
    if path.is_file():
        if path.stat().st_nlink != 1:
            raise ValueError(f"hard-linked generated file: {path}")
        if path.read_bytes() == value:
            return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value)


def main():
    source, lock, output = (Path(p).absolute() for p in sys.argv[1:])
    check_path(lock)
    record = json.loads(lock.read_bytes())["projects"]["InfiniOps"]
    if record["revision"] != "1ca4777610d77e9063fffdb975ab35da8466104d":
        raise ValueError("unexpected fixed InfiniOps revision")
    # base/ and operator.h come from the compatibility SDK.
    headers = (
        "native/cpu/ops/top_k_top_p_sampling_from_logits/kernel.h",
        "native/cpu/caster_.h",
        "dispatcher.h",
        "caster.h",
        "common/traits.h",
        "data_type.h",
        "device.h",
        "tensor.h",
    )
    payloads = {}
    for name in headers:
        path = source / "src" / name
        check_path(path)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != record["files"]["src/" + name]:
            raise ValueError(f"fixed source hash mismatch: {path}")
        payloads[name] = data
    for name, data in payloads.items():
        write_if_changed(output / name, data)
    inputs = "".join((source / "src" / name).as_posix() + "\n" for name in headers)
    write_if_changed(output / "source-inputs.txt", inputs.encode("utf-8"))


if __name__ == "__main__":
    main()
