"""Run independent test commands concurrently, serializing each physical card.

Run on the device host or use a remote wrapper that also locks the physical
card there. An idle check exits zero only when the card is safe to use.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import time


def _argv(value):
    return isinstance(value, list) and value and all(isinstance(x, str) and x for x in value)


def groups(jobs):
    result = {}
    ids = set()
    for job in jobs:
        for key in ("id", "resource"):
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", job[key]):
                raise ValueError("invalid " + key)
        if job["id"] in ids:
            raise ValueError("duplicate job id")
        ids.add(job["id"])
        if not _argv(job["idle"]) or not _argv(job["argv"]):
            raise ValueError("expected idle and runner argument vectors")
        result.setdefault(job["resource"], []).append(job)
    if not result:
        raise ValueError("empty matrix")
    return result


def run_matrix(jobs, output, locks, *, workers=5, interval=2):
    buckets = groups(jobs)
    if workers < 1 or not 0 < interval <= 60:
        raise ValueError("invalid concurrency or idle check interval")
    output.mkdir(parents=True, exist_ok=False)
    locks.mkdir(parents=True, exist_ok=True, mode=0o700)

    def run_bucket(pair):
        resource, queue = pair
        results = []
        with (locks / (resource + ".lock")).open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return [dict(id=j["id"], resource=resource, state="locked") for j in queue]
            for job in queue:
                item = dict(id=job["id"], resource=resource, state="busy")
                results.append(item)
                env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
                env.update(job.get("env", {}))
                path = output / job["id"]
                path.mkdir()
                try:
                    with (path / "idle.log").open("wb") as log:
                        for attempt in range(2):
                            if attempt:
                                time.sleep(interval)
                            if subprocess.run(job["idle"], stdout=log, stderr=subprocess.STDOUT,
                                              env=env, timeout=45).returncode:
                                break
                        else:
                            item["state"] = "ready"
                    if item["state"] == "ready":
                        with (path / "stdout.log").open("wb") as out, (path / "stderr.log").open("wb") as err:
                            code = subprocess.run(job["argv"], stdout=out, stderr=err, env=env).returncode
                            item.update(state="completed" if code == 0 else "failed", returncode=code)
                except (OSError, subprocess.TimeoutExpired) as exc:
                    item.update(state="error", reason=str(exc))
        return results

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = [item for batch in pool.map(run_bucket, buckets.items()) for item in batch]
    (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--locks", type=Path, default=Path.home() / ".cache/infiniops/locks")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    results = run_matrix(json.loads(args.matrix.read_text()), args.output, args.locks, workers=args.workers)
    return int(any(row["state"] != "completed" for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
