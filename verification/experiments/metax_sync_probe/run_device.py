"""Run the bounded, old-wheel-only MetaX synchronization diagnosis on card 7."""

import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import time

from summarize import summarize


METRICS = ("reset_ns", "prefill_ns", "decode_ns", "request_ns")
ORDERS = (("control", "empty", "record"), ("record", "empty", "control"))
NORMAL_BELOW_NS = 100_000_000
MIN_NORMAL = 60
MAX_OVERHEAD = 0.02
EXTRA_RECORDS = 4
EPISODE_LENGTH = 5
WORKER_TIMEOUT_S = 180
PREDECESSOR_TIMEOUT_S = 1800
EXPECTED = {
    "plan": "bf13a50501616b636a022f652ba80c7d152021fd0bbfc3817ad497b6eb6fe34c",
    "timeline": "d1d17fe245db4c038bc9d39f4cc0b184ec338ff121f31fec7a8352937ad5dd6d",
    "old_wheel": "c6bff1de7c4bde21c69ecc1ca5fb10de3ebd53f7cc3e5201e808e028d35adcad",
    "probe": "ad588de16dd166482a2c8eb1e515fc7bfd88e3eb191277fb958a7291d861681d",
    "runtime": "33d084c513fddf4b4f2a65adbba94c5054e1f71028cca12258734473900e4db2",
    "adapter": "b2aa94c6bdb35aa48c6858814c5f1c3abe1c27b1dd0f9449300ec067a859aea2",
    "summarize": "32d90e860cc84c4e6531dda1089c85e4479429a10933db4b562a0dcc3c51020e",
}


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def write_json(path, contents):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(contents, stream, indent=2)
        stream.write("\n")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def predecessor_finished(task, pid):
    require(int((task / "controller.pid").read_text()) == pid, "predecessor PID changed")
    exit_path = task / "controller.exit"
    process = subprocess.run(["ps", "-p", str(pid), "-o", "stat="],
                             check=False, text=True, capture_output=True)
    alive = process.returncode == 0 and not process.stdout.lstrip().startswith("Z")
    if alive or not exit_path.is_file() or not exit_path.read_text().strip():
        return None
    return int(exit_path.read_text())


def snapshot(path):
    with path.open("xb") as stream:
        subprocess.run(["/usr/bin/mx-smi", "-i", "7"], stdout=stream, stderr=subprocess.STDOUT,
                       check=True, timeout=10)
    data = path.read_text()
    require(re.search(r"0000:3c:00.0.*0% *Disabled", data) and "no process found" in data
            and "Available" in data and "350W" in data and "3.5.3.18" in data,
            f"card identity, clock policy or exclusive admission failed at {path.name}")


def read_worker(path):
    with path.open() as stream:
        reports = [json.loads(line) for line in stream if line.startswith("{")]
    report, = (item for item in reports if item["status"] == "PUBLISHED_REQUESTS_COMPLETED")
    return report


def fingerprint(report):
    return {name: report[name] for name in (
        "device", "gpu", "graph_requested", "libraries", "model_dtype",
        "model_lock_sha256", "model_manifest", "requests", "tokenizer_ids",
    )}


def summarize_arms(armed, control):
    if not armed or not control:
        return None
    return {metric: armed[metric] / control[metric] - 1 for metric in METRICS}


def complete_episode(samples):
    # Admission uses only the existing 100 ms split. Natural slow-state
    # attribution needs at least five consecutive requests and five neighbors.
    steady = samples[5:]
    slow = [row["decode_ns"] > NORMAL_BELOW_NS for row in steady]
    episodes = []
    index = 0
    while index < len(slow):
        if not slow[index]:
            index += 1
            continue
        end = index
        while end < len(slow) and slow[end]:
            end += 1
        before = list(range(index - EPISODE_LENGTH, index))
        after = list(range(end, end + EPISODE_LENGTH))
        neighbors = [side for side in (before, after) if side[0] >= 0 and side[-1] < len(slow)
                     and not any(slow[item] for item in side)]
        if end - index >= EPISODE_LENGTH and neighbors:
            episodes.append({"slow_requests": [index + 1, end],
                             "adjacent_normal_requests": [[s[0] + 1, s[-1] + 1] for s in neighbors]})
        index = end
    return episodes


def run(task, result, predecessor, predecessor_pid):
    base = task.parent
    old = base / "qwen3-fixed-old-light-cpu-20261122-r2"
    timestamped = base / "qwen3-fixed-old-thread-cpu-20261122-r1"
    site = base / "qwen3-fixed-old-formal-narrow-aa-20261122-r4/left-site"
    paths = {
        "plan": old / "plan.json", "timeline": timestamped / "probe_metax_request_timeline.py",
        "old_wheel": base / "lm-abi1-old-reference-r3/offline-build/dist/infinilm-0.1.0-cp310-cp310-linux_x86_64.whl",
        "probe": task / "host-r2/libinfiniops_metax_sync_probe.so",
        "runtime": Path("/opt/maca/lib/libmcruntime.so"),
        "adapter": task / "run_old_timeline.py", "summarize": task / "summarize.py",
    }
    hashes = {name: sha(path) for name, path in paths.items()}
    require(hashes == EXPECTED, "fixed inputs differ")
    plan = json.loads(paths["plan"].read_text())
    require(plan["gpu"] == 7 and plan["worker_cpu_list"] == [36, 37, 38, 39]
            and plan["workload"] == [17, 1, 16] and plan["timed_requests"] == 90,
            "wrong fixed workload")
    reference_path = old / "arm-02-cpu.log"
    require(sha(reference_path) == "67708e68c535f675565bd5fbb72f2c2f62499119d701600e7c4f7da43794339f",
            "fixed old reference output differs")
    reference = fingerprint(read_worker(reference_path))
    require(reference["libraries"] == plan["old_libraries"], "wrong old wheel runtime closure")
    write_json(result / "frozen.json", {
        "hashes": hashes, "predecessor_pid": predecessor_pid, "orders": ORDERS,
        "min_normal_out_of_90": MIN_NORMAL, "normal_below_or_equal_ns": NORMAL_BELOW_NS,
        "absolute_median_difference_limit_each_metric": MAX_OVERHEAD, "extra_records": EXTRA_RECORDS,
        "minimum_episode_length": EPISODE_LENGTH, "worker_timeout_s": WORKER_TIMEOUT_S,
        "formal_calibration": False, "candidate": False,
    })
    print(f"WAITING_PREDECESSOR {predecessor_pid}", flush=True)
    started = time.monotonic()
    while (exit_code := predecessor_finished(predecessor, predecessor_pid)) is None:
        require(time.monotonic() - started < PREDECESSOR_TIMEOUT_S, "predecessor still active")
        time.sleep(10)
    write_json(result / "predecessor.json", {"pid": predecessor_pid, "exit_code": exit_code})
    with ExitStack() as stack:
        for name in (".c500-7-conformance-lock", "gemm-health-device-test.lock"):
            lock = stack.enter_context((base / name).open("ab"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        env = os.environ.copy()
        for name in ("LD_PRELOAD", "MACA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES",
                     "HIP_VISIBLE_DEVICES", "PYTHONHOME"):
            env.pop(name, None)
        env.update(
            PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
            PYTHONPATH=":".join(str(base / path) for path in plan["python_paths"]),
            LD_LIBRARY_PATH=":".join([str(site / "infinilm/_lib")] +
                                     [str(base / path) for path in plan["native_paths"]]),
        )
        receipts = {}

        def one(tag, arm):
            print(f"STARTING {tag} {arm}", flush=True)
            snapshot(result / f"{tag}-admit-a.smi")
            time.sleep(2)
            snapshot(result / f"{tag}-admit-b.smi")
            target = result / f"{tag}.log"
            ledger = result / f"{tag}.tsv"
            args = ["timeout", "--kill-after=10s", f"{WORKER_TIMEOUT_S}s",
                    "taskset", "-c", "36-39", plan["python"], "-B", "-u", str(paths["adapter"]),
                    "--timeline", str(paths["timeline"]), "--plan", str(paths["plan"]),
                    "--site", str(site), "--cpu-split"]
            process_env = env.copy()
            if arm != "control":
                process_env.update(LD_PRELOAD=str(paths["probe"]),
                                   INFINIOPS_SYNC_PROBE_RUNTIME=str(paths["runtime"]))
            if arm == "record":
                args += ["--sync-ledger", str(ledger)]
            with target.open("xb") as stream:
                process = subprocess.run(args, env=process_env, stdout=stream, stderr=subprocess.STDOUT,
                                         check=False)
            (result / f"{tag}.exit").write_text(f"{process.returncode}\n")
            snapshot(result / f"{tag}-released.smi")
            require(process.returncode == 0, f"{tag} exited {process.returncode}; see {target}")
            report = read_worker(target)
            require(fingerprint(report) == reference, f"{tag}: wheel, tokens, logits or route changed")
            latency, = report["latency_screen"]
            samples = latency["samples"]
            require(len(samples) == 95 and
                    [row["warmup"] for row in samples] == [True] * 5 + [False] * 90,
                    f"{tag}: workload samples changed")
            normal = [row for row in samples[5:] if row["decode_ns"] <= NORMAL_BELOW_NS]
            measured = {
                "arm": arm, "log_sha256": sha(target), "normal_requests": len(normal),
                "normal_medians": {key: median(row[key] for row in normal) for key in METRICS}
                if len(normal) >= MIN_NORMAL else None,
                "episodes": complete_episode(samples),
            }
            if arm == "record":
                attribution = summarize(target, ledger)
                require(all(
                    all(not data["failed"] for data in api.values())
                    for item in attribution["requests"] for api in item["sync_by_api_and_thread"].values()
                ), f"{tag}: unexpected synchronization error")
                measured["decode_sync_calls"] = sum(
                    data["calls"] for item in attribution["requests"]
                    for key, data in item["sync_by_api_and_thread"]["decode"].items()
                    if key.startswith("stream/")
                )
                require(measured["decode_sync_calls"] >= 16 * 90,
                        f"{tag}: missing rank-worker synchronization")
                measured.update(ledger_sha256=sha(ledger), recorded_calls=attribution["recorded"])
                write_json(result / f"{tag}-attribution.json", attribution)
            receipts[tag] = measured
            write_json(result / f"{tag}-receipt.json", measured)
            print(f"FINISHED {tag}", flush=True)

        for series, order in enumerate(ORDERS, 1):
            for arm in order:
                one(f"series-{series}-{arm}", arm)
        effects = {
            f"series-{series}-{arm}": summarize_arms(
                receipts[f"series-{series}-{arm}"]["normal_medians"],
                receipts[f"series-{series}-control"]["normal_medians"],
            )
            for series in range(1, len(ORDERS) + 1) for arm in ("empty", "record")
        }
        overhead_pass = all(values and all(abs(x) <= MAX_OVERHEAD for x in values.values())
                            for values in effects.values())
        captured = [name for name in effects if name.endswith("-record") and receipts[name]["episodes"]]
        write_json(result / "overhead.json", {"passed": overhead_pass, "differences": effects})
        if overhead_pass and not captured:
            controls = {key: median(receipts[f"series-{series}-control"]["normal_medians"][key]
                                    for series in range(1, len(ORDERS) + 1)) for key in METRICS}
            for index in range(EXTRA_RECORDS):
                tag = f"additional-{index + 1}-record"
                one(tag, "record")
                effect = summarize_arms(receipts[tag]["normal_medians"], controls)
                if effect and all(abs(x) <= MAX_OVERHEAD for x in effect.values()) and receipts[tag]["episodes"]:
                    captured.append(tag)
                    break
        write_json(result / "result.json", {
            "overhead_pass": overhead_pass, "eligible_slow_episodes": captured if overhead_pass else [],
            "measurements": receipts, "formal_calibration": False, "candidate": False,
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predecessor", type=Path, required=True)
    parser.add_argument("--predecessor-pid", type=int, required=True)
    args = parser.parse_args()
    args.output.mkdir()
    run(Path(__file__).resolve().parent, args.output.resolve(), args.predecessor.resolve(),
        args.predecessor_pid)


if __name__ == "__main__":
    main()
