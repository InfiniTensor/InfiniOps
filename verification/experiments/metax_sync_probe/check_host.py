"""Compile with MACA's API declarations, then test with a host-only runtime."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


TIMELINE_FIXTURE = """\
import ctypes
import errno
import os
import sys

def screen(value):
    owner = ctypes.CDLL(os.environ["INFINIOPS_SYNC_PROBE_RUNTIME"])
    api = ctypes.CDLL(None, use_errno=True).mcStreamSynchronize
    api.argtypes = [ctypes.c_void_p]
    api.restype = ctypes.c_int
    ctypes.set_errno(errno.EDOM)
    if api(None) != 0 or owner.fake_stream_calls() != 1:
        raise RuntimeError("timeline did not forward")
    return value

def main():
    if sys.argv[1:] != ["--site", "separate-wheel", "--cpu-split"]:
        raise RuntimeError("timeline args changed")
    print(screen("original-screen-return"))
"""


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def compile_and_test(include, output, cxx):
    source = Path(__file__).resolve().parent
    output.mkdir(parents=True)
    fake = output / "libfake_mcruntime.so"
    probe = output / "libinfiniops_metax_sync_probe.so"
    consumer = output / "host_consumer"
    options = [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
               "-I", str(include), "-pthread"]
    subprocess.run([*options, "-fPIC", "-shared", str(source / "fake_runtime.cc"),
                    "-o", str(fake)], check=True)
    subprocess.run([*options, "-fPIC", "-shared", str(source / "probe.cc"),
                    "-o", str(probe), "-ldl"], check=True)
    subprocess.run([*options, str(source / "host_consumer.cc"), "-o", str(consumer),
                    "-L", str(output), "-Wl,-rpath,$ORIGIN", "-lfake_mcruntime",
                    "-ldl"], check=True)
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    for arm in ("control", "empty", "record"):
        if arm != "control":
            env.update(LD_PRELOAD=str(probe), INFINIOPS_SYNC_PROBE_RUNTIME=str(fake))
        ledger = output / f"{arm}.tsv"
        result = subprocess.run([str(consumer), arm, str(ledger)], env=env,
                                check=True, capture_output=True, text=True)
        require(result.stdout.strip() == "stream=8 device=4 arguments-returns-errno=preserved",
                f"{arm}: expected unchanged calls")
        if arm == "control":
            require(not ledger.exists(), "control altered the trace path")
            continue
        with ledger.open() as stream:
            receipt = stream.readline().strip().split("\t")
            rows = list(csv.DictReader(stream, delimiter="\t"))
        require(receipt == ["attempts", "6" if arm == "record" else "0", "capacity", "65536"],
                f"{arm}: unexpected recorder header")
        if arm == "empty":
            require(not rows, "empty probe emitted rows")
            continue
        require(len(rows) == 6 and len({row["tid"] for row in rows}) == 2,
                "expected exactly three records from each thread")
        signatures = sorted((row["api"], int(row["stream"]), int(row["status"]))
                            for row in rows)
        require(signatures == sorted([("device", 0, 1), ("stream", 0, 0),
                                      ("stream", 0xa012, 1)] * 2),
                "recorded API, stream or result changed")
        for row in rows:
            for clock in ("wall", "cpu"):
                require(int(row[f"end_{clock}_ns"]) >= int(row[f"start_{clock}_ns"]) > 0,
                        "invalid monotonic or thread CPU timestamp")
    fixture = output / "timeline_fixture.py"
    fixture.write_text(TIMELINE_FIXTURE, encoding="utf-8")
    adapter_ledger = output / "adapter.tsv"
    adapter = subprocess.run(
        [sys.executable, str(source / "run_old_timeline.py"), "--timeline", str(fixture),
         "--sync-ledger", str(adapter_ledger), "--site", "separate-wheel", "--cpu-split"],
        env=env, check=True, capture_output=True, text=True,
    )
    require(adapter.stdout.strip() == "original-screen-return",
            "wrapper changed the timeline's result")
    require(adapter_ledger.read_text().splitlines()[0] == "attempts\t1\tcapacity\t65536",
            "wrapper missed the directly forwarded native call")
    env["INFINIOPS_SYNC_PROBE_RUNTIME"] = str(probe)
    bad = subprocess.run([str(consumer), "record", str(output / "bad.tsv")], env=env,
                         capture_output=True, text=True)
    require(bad.returncode == 125 and "fixed runtime" in bad.stderr,
            "wrong library should fail closed")
    needed = subprocess.run(["readelf", "-d", str(probe)], check=True, capture_output=True,
                            text=True).stdout
    require(not any(name in needed for name in ("mcruntime", "maca", "cuda")),
            "recorder links a device runtime")
    return {
        "control_empty_record_native_calls_each": {"stream": 8, "device": 4},
        "empty_rows": 0,
        "record_rows": 6,
        "record_threads": 2,
        "timeline_adapter_native_calls": 1,
        "wrong_library_exit": bad.returncode,
        "device_used": False,
        "sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in (fake, probe, consumer, output / "record.tsv",
                                output / "empty.tsv", adapter_ledger)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include", type=Path, default=Path("/opt/maca/include"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cxx", default="g++")
    params = parser.parse_args()
    print(json.dumps(compile_and_test(params.include.resolve(), params.output.resolve(),
                                      params.cxx), indent=2))


if __name__ == "__main__":
    main()
