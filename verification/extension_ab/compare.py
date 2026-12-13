"""Run paired short screens on one explicitly reserved idle GPU (Linux)."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time
import subprocess


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("gpu", type=int)
    parser.add_argument("rt", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dependency-dir", type=Path, action="append", default=[],
                        help="Extra runtime directory required by both products, e.g. fixed Torch lib")
    args = parser.parse_args()
    extra = [str(d.resolve(strict=True)) for d in args.dependency_dir]
    runtime = (args.rt / "lib/libinfinirt.so").resolve(strict=True)
    raw = []
    info = {"rt": sha(runtime), "arms": raw}
    if extra:
        info["dependency_dirs"] = extra
    for arm in "ABBA" * 4:
        if raw:
            time.sleep(1.5)  # Leave the previous process outside the utilization sample.
        gpu = subprocess.check_output([
            "nvidia-smi", "-i", str(args.gpu),
            "--query-gpu=uuid,name,memory.used,utilization.gpu", "--format=csv,noheader,nounits"
        ], text=True).strip()
        uuid, name, memory, busy = gpu.split(", ")
        if int(memory) > 32 or int(busy) > 5 or uuid != info.setdefault("device", uuid):
            raise RuntimeError(f"device unavailable: {gpu}")
        mode = "old" if arm == "A" else "new"
        library = Path(f"sdk-{mode}/lib/libinfiniops.so").resolve(strict=True)
        exe = Path(f"probe-{mode}/extension_ab").resolve(strict=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid,
                   LD_LIBRARY_PATH=":".join([str(library.parent), str(runtime.parent),
                                             "/usr/local/cuda-12.9/lib64", *extra]))
        result = subprocess.run([exe], env=env, capture_output=True, text=True, timeout=90)
        if result.returncode or set(result.stderr.splitlines()) != {str(library), str(runtime)}:
            raise RuntimeError(result.stderr)
        values = {}
        for line in result.stdout.splitlines():
            rows, metric, us = line.split()
            values[rows + "/" + metric] = float(us)
        if len(values) != 12 or not all(0 < v < math.inf for v in values.values()):
            raise ValueError("missing or invalid timing")
        raw.append(dict(arm=arm, sdk=sha(library), consumer=sha(exe), us=values))
        print(len(raw), name, arm, values, flush=True)
    summary = {}
    for key in raw[0]["us"]:
        a, b = [[row["us"][key] for row in raw if row["arm"] == arm] for arm in "AB"]
        ratio = statistics.median(y / x for x, y in zip(a, b))
        summary[key] = dict(old_us=statistics.median(a), new_us=statistics.median(b),
                            paired_change_pct=round((ratio - 1) * 100, 3))
    info.update(summary=summary, gpu=name)
    args.output.write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
