"""Alternating same-source Add64 performance screen; never a qualification PASS."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import statistics
import subprocess
import sys
import time


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def command(args, directory, label, env, required=True):
    started = time.time()
    result = subprocess.run(args, env=env, capture_output=True, text=True, timeout=1800)
    (directory / (label + ".stdout.log")).write_text(result.stdout, encoding="utf-8")
    (directory / (label + ".stderr.log")).write_text(result.stderr, encoding="utf-8")
    write(
        directory / (label + ".command.json"),
        {
            "argv": args,
            "exit_code": result.returncode,
            "started_unix": started,
            "elapsed_seconds": time.time() - started,
        },
    )
    if required and result.returncode:
        raise RuntimeError(f"{label} failed with exit {result.returncode}")
    return result


def gpu_environment(directory, label, env):
    return command(
        [
            "nvidia-smi",
            "--query-gpu=index,name,uuid,driver_version,pstate,clocks.sm,clocks.mem,utilization.gpu,power.draw,temperature.gpu",
            "--format=csv,noheader",
        ],
        directory,
        label,
        env,
        required=False,
    ).stdout


def metrics(rows):
    result = {}
    for row in rows:
        if row["kind"] != "measurement":
            continue
        if not row.get("output_verified"):
            raise ValueError("unverified benchmark result")
        prefix = "/".join(row[k] for k in ("device", "path", "completion"))
        for metric in ("host_loop_ns_per_op", "completed_ns_per_op"):
            key = prefix + "/" + metric
            value = row[metric]
            if key in result or not math.isfinite(value) or value <= 0:
                raise ValueError("invalid or duplicate benchmark measurement")
            result[key] = value
    return result


def summarize(pairs):
    output = {}
    keys = set(pairs[0]["legacy"])
    if any(
        set(pair[side]) != keys for pair in pairs for side in ("legacy", "candidate")
    ):
        raise ValueError("benchmark cases differ between runs")
    for key in sorted(keys):
        old = [pair["legacy"][key] for pair in pairs]
        new = [pair["candidate"][key] for pair in pairs]
        ratios = [b / a for a, b in zip(old, new)]
        logs = [math.log(ratio) for ratio in ratios]
        rng = random.Random(1181)
        bootstrap = sorted(
            math.exp(statistics.mean(rng.choices(logs, k=len(logs))))
            for _ in range(10000)
        )
        output[key] = {
            "legacy_ns_per_op": old,
            "candidate_ns_per_op": new,
            "paired_candidate_over_legacy": ratios,
            "legacy_median": statistics.median(old),
            "candidate_median": statistics.median(new),
            "median_paired_ratio": statistics.median(ratios),
            "geometric_mean_paired_ratio": math.exp(statistics.mean(logs)),
            "bootstrap_95_percent_geomean_ratio": [bootstrap[250], bootstrap[9749]],
            "pairs_candidate_slower": sum(ratio > 1 for ratio in ratios),
            # A triage flag chosen before observing data; its absence is NOT PASS.
            "investigate_regression": statistics.median(ratios) > 1.10
            and bootstrap[250] > 1.05,
        }
    return output


def screen(args):
    if args.pairs < 10:
        raise ValueError("at least ten alternating pairs are required")
    if args.work.exists():
        raise FileExistsError(
            "work directory must be fresh; prior evidence is never overwritten"
        )
    args.work.mkdir(parents=True)
    env = dict(os.environ)
    for name in ("LD_PRELOAD", "LD_AUDIT", "LD_LIBRARY_PATH"):
        env.pop(name, None)
    env.update(
        OMP_NUM_THREADS="1",
        OMP_DYNAMIC="FALSE",
        OMP_MAX_ACTIVE_LEVELS="1",
        CUDA_VISIBLE_DEVICES="0",
    )
    if hasattr(os, "sched_getaffinity"):
        allowed = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {args.cpu if args.cpu is not None else allowed[0]})
    spec = {
        "purpose": "screen only; no functional/performance qualification PASS",
        "utc": datetime.now(timezone.utc).isoformat(),
        "pairs": args.pairs,
        "pair_order": "legacy,candidate for even pair; candidate,legacy for odd pair",
        "source": str(args.source),
        "source_sha256": sha(args.source),
        "runner_sha256": sha(__file__),
        "device": args.device,
        "iterations": {"cpu": 50000, "gpu_batch": 4000, "gpu_sync": 1000},
        "warmup_iterations": {"cpu": 2000, "gpu": 200},
        "metrics": [
            "CPU Call/prepared completed ns/op",
            "GPU Call/prepared batch host submission ns/op",
            "GPU Call/prepared batch completed ns/op",
            "GPU Call/prepared per-call-sync completed ns/op",
        ],
        "triage_rule": "median paired ratio >1.10 AND bootstrap95 lower bound >1.05; absence never means PASS",
        "platform": platform.platform(),
        "python": sys.version,
        "cpu_affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "controlled_environment": {
            key: env[key]
            for key in (
                "OMP_NUM_THREADS",
                "OMP_DYNAMIC",
                "OMP_MAX_ACTIVE_LEVELS",
                "CUDA_VISIBLE_DEVICES",
            )
        },
    }
    write(args.work / "protocol.json", spec)
    try:
        command([args.compiler, "--version"], args.work, "compiler-version", env)
        command(["lscpu"], args.work, "cpu-environment", env)
        gpu_environment(args.work, "gpu-before", env)
        binaries, environments, artifacts = {}, {}, {}
        for label, sdk in (
            ("legacy", args.legacy_sdk),
            ("candidate", args.candidate_sdk),
        ):
            directory = args.work / label
            directory.mkdir()
            binary = directory / "bench_lm_call"
            runenv = dict(env, LD_LIBRARY_PATH=f"{sdk / 'lib'}:{args.cuda / 'lib64'}")
            build = [
                args.compiler,
                "-std=c++17",
                "-O3",
                "-DNDEBUG",
                "-D_GLIBCXX_USE_CXX11_ABI=0",
                "-I" + str(sdk / "include"),
                "-I" + str(args.cuda / "include"),
                str(args.source),
                "-L" + str(sdk / "lib"),
                "-Wl,-rpath," + str(sdk / "lib"),
                "-linfiniops",
                "-linfinirt",
                "-L" + str(args.cuda / "lib64"),
                "-lcudart",
                "-o",
                str(binary),
            ]
            command(build, directory, "compile", runenv)
            loaded = command(
                ["ldd", str(binary)], directory, "loaded-libraries", runenv
            ).stdout
            match = re.search(r"libinfiniops\.so\s+=>\s+(\S+)", loaded)
            if (
                not match
                or Path(match[1]).resolve() != (sdk / "lib/libinfiniops.so").resolve()
            ):
                raise ValueError("benchmark resolved an unexpected InfiniOps library")
            libraries = {}
            for name, path in re.findall(r"(\S+)\s+=>\s+(\S+)", loaded):
                if name in {
                    "libinfiniops.so",
                    "libinfinirt.so",
                    "sampling.so",
                    "libtvm_ffi.so",
                }:
                    libraries[name] = {
                        "path": str(Path(path).resolve()),
                        "sha256": sha(path),
                    }
            artifacts[label] = {
                "binary_sha256": sha(binary),
                "sdk": str(sdk),
                "libraries": libraries,
                "run_environment": {
                    "LD_LIBRARY_PATH": runenv["LD_LIBRARY_PATH"],
                    **spec["controlled_environment"],
                },
            }
            binaries[label], environments[label] = binary, runenv
            # CPU-only first execution catches protocol errors without touching GPU state.
            smoke = command(
                [
                    str(binary),
                    "--device",
                    "cpu",
                    "--cpu-iterations",
                    "1000",
                    "--cpu-warmup",
                    "100",
                ],
                directory,
                "cpu-smoke",
                runenv,
            )
            metrics([json.loads(line) for line in smoke.stdout.splitlines()])
        write(args.work / "artifacts.json", artifacts)
        pairs = []
        for pair in range(args.pairs):
            directory = args.work / f"pair-{pair:02d}"
            directory.mkdir()
            item = {}
            for label in (
                ("legacy", "candidate") if pair % 2 == 0 else ("candidate", "legacy")
            ):
                gpu_environment(directory, label + "-gpu-before", env)
                result = command(
                    [str(binaries[label]), "--device", args.device],
                    directory,
                    label,
                    environments[label],
                )
                rows = [json.loads(line) for line in result.stdout.splitlines()]
                write(directory / (label + ".raw.json"), rows)
                item[label] = metrics(rows)
                expected = (
                    4 if args.device == "cpu" else 8 if args.device == "gpu" else 12
                )
                if len(item[label]) != expected:
                    raise ValueError("missing benchmark cases")
                gpu_environment(directory, label + "-gpu-after", env)
            pairs.append(item)
            print(f"completed pair {pair + 1}/{args.pairs}", flush=True)
        result = {
            "status": "SCREEN_COMPLETE",
            "qualification": "NOT_EVALUATED",
            "metrics": summarize(pairs),
        }
        write(args.work / "report.json", result)
        gpu_environment(args.work, "gpu-after", env)
        print(json.dumps(result, indent=2), flush=True)
    except Exception as error:
        write(
            args.work / "failure.json",
            {"status": "FAILED", "qualification": "NOT_EVALUATED", "error": str(error)},
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-sdk", type=Path, required=True)
    parser.add_argument("--candidate-sdk", type=Path, required=True)
    parser.add_argument("--cuda", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--compiler", default="g++")
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--device", choices=("cpu", "gpu", "all"), default="all")
    options = parser.parse_args()
    for field in ("legacy_sdk", "candidate_sdk", "cuda", "source", "work"):
        setattr(options, field, getattr(options, field).resolve())
    screen(options)
