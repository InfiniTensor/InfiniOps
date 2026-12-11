"""Fixed Add64 plus RMS legacy/modern screening. Never a qualification PASS."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import re
import sys

import screen_lm_call_performance as common


FIXTURES = {"1x64": 50000, "4x4096": 512}


def rms_metrics(rows, device, modern, smoke=False):
    expected = {}
    call = "functional" if modern else "call"
    for fixture, cpu_count in FIXTURES.items():
        paths = (
            [(call, "cpu_complete", cpu_count), ("prepared", "cpu_complete", cpu_count)]
            if device == "cpu"
            else [
                (p, c, n)
                for c, n in (("batch", 4000), ("per_call_sync", 1000))
                for p in (call, "prepared")
            ]
        )
        paths.append(("prepare", "host_prepare", 256))
        for path, completion, count in paths:
            expected[(fixture, path, completion)] = 3 if smoke else count
    observed, initializations, result = set(), set(), {}
    for row in rows:
        if row.get("device") != device:
            raise ValueError("wrong RMS measurement device")
        if row.get("kind") == "initialization":
            name = row.get("fixture")
            if (
                name not in FIXTURES
                or name in initializations
                or row.get("workspace_bytes") != 0
            ):
                raise ValueError("invalid RMS initialization")
            physical = "cpu" if device == "cpu" else "nvidia"
            if modern and not row.get("provider_id", "").startswith(
                f"lm.native.{physical}.rms_norm.0:"
            ):
                raise ValueError(
                    "modern RMS did not select the pinned physical provider"
                )
            if not modern and row.get("legacy_slot") != 0:
                raise ValueError("legacy RMS slot changed")
            initializations.add(name)
            continue
        if row.get("kind") != "measurement":
            raise ValueError("unknown RMS record")
        key = (row.get("fixture"), row.get("path"), row.get("completion"))
        if (
            key not in expected
            or key in observed
            or row.get("iterations") != expected[key]
        ):
            raise ValueError(
                "missing/duplicate/wrong RMS measurement or iteration count"
            )
        observed.add(key)
        warmup = 16 if key[1] == "prepare" else 2 if smoke else 200
        if row.get("warmup_iterations") != warmup:
            raise ValueError("RMS warmup protocol changed")
        if row.get("output_verified") is not True or not math.isfinite(
            row.get("checksum", float("nan"))
        ):
            raise ValueError("RMS output is unverified")
        for metric in ("host_loop_ns_per_op", "completed_ns_per_op"):
            value = row.get(metric)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError("invalid RMS timing")
            # Canonical role supports explicit modern-functional vs legacy-Call
            # comparison. Original path labels remain in immutable raw records.
            role = "call" if key[1] == "functional" else key[1]
            result["/".join((device, key[0], role, key[2], metric))] = value
    if observed != set(expected) or initializations != set(FIXTURES):
        raise ValueError("incomplete RMS benchmark coverage")
    return result


def add_metrics(rows, device, smoke=False):
    measurements = [r for r in rows if r.get("kind") == "measurement"]
    expected = {
        (p, c): n for c, n in (("cpu_complete", 50000),) for p in ("call", "prepared")
    }
    if device == "gpu":
        expected = {
            (p, c): n
            for c, n in (("batch", 4000), ("per_call_sync", 1000))
            for p in ("call", "prepared")
        }
    observed = set()
    for row in measurements:
        key = (row.get("path"), row.get("completion"))
        count = 1000 if smoke else expected.get(key)
        if (
            row.get("device") != device
            or key not in expected
            or key in observed
            or row.get("iterations") != count
            or row.get("elements") != 64
        ):
            raise ValueError("invalid Add64 benchmark coverage")
        observed.add(key)
    if observed != set(expected):
        raise ValueError("incomplete Add64 benchmark coverage")
    return common.metrics(rows)


def summaries(pairs):
    def compare(old, new):
        return common.summarize(
            [{"legacy": p[old], "candidate": p[new]} for p in pairs]
        )

    return {
        "add_candidate_legacy_over_old_legacy": compare("add_old", "add_new"),
        "rms_candidate_legacy_over_old_legacy": compare("rms_old", "rms_new"),
        "rms_candidate_modern_over_old_legacy": compare("rms_old", "rms_modern"),
        "rms_candidate_modern_over_candidate_legacy": compare("rms_new", "rms_modern"),
    }


def loaded_libraries(binary, sdk, directory, env):
    output = common.command(
        ["ldd", str(binary)], directory, "loaded-libraries", env
    ).stdout
    libraries = {}
    for name, path in re.findall(r"(\S+)\s+=>\s+(\S+)", output):
        if name in {
            "libinfiniops.so",
            "libinfinirt.so",
            "sampling.so",
            "libtvm_ffi.so",
        }:
            resolved = Path(path).resolve()
            if (
                name in {"libinfiniops.so", "libinfinirt.so"}
                and resolved != (sdk / "lib" / name).resolve()
            ):
                raise ValueError("unexpected SDK library identity")
            libraries[name] = {"path": str(resolved), "sha256": common.sha(resolved)}
    if not {"libinfiniops.so", "libinfinirt.so"} <= set(libraries):
        raise ValueError("missing SDK library identity")
    return libraries


def screen(args):
    if args.pairs != 10:
        raise ValueError("this frozen screen requires exactly ten pairs")
    if args.work.exists():
        raise FileExistsError("work must be fresh; no previous evidence is overwritten")
    args.work.mkdir(parents=True)
    env = dict(os.environ)
    for field in ("LD_LIBRARY_PATH", "LD_PRELOAD", "LD_AUDIT"):
        env.pop(field, None)
    env.update(
        OMP_NUM_THREADS="1",
        OMP_DYNAMIC="FALSE",
        OMP_MAX_ACTIVE_LEVELS="1",
        CUDA_VISIBLE_DEVICES=str(args.gpu),
    )
    if hasattr(os, "sched_getaffinity"):
        allowed = os.sched_getaffinity(0)
        if args.cpu not in allowed:
            raise ValueError("CPU affinity is outside the allowed mask")
        os.sched_setaffinity(0, {args.cpu})
    protocol = {
        "status": "SCREEN_PROTOCOL_FIXED_BEFORE_OBSERVATION",
        "qualification": "NOT_EVALUATED",
        "utc": datetime.now(timezone.utc).isoformat(),
        "device": args.device,
        "physical_gpu": args.gpu,
        "logical_gpu": 0,
        "cpu_affinity": [args.cpu],
        "pairs": 10,
        "order": "even: Add old,new; RMS old,new,modern; odd: exact reverse within each family",
        "sources": {
            str(p): common.sha(p)
            for p in (
                args.add_source,
                args.rms_source,
                Path(__file__),
                Path(common.__file__),
            )
        },
        "add": "unchanged Add64 source, counts, warmups, output oracle and timing metrics",
        "rms": {
            "dtype": "float32",
            "epsilon": 0.25,
            "fixtures_cpu_iterations": FIXTURES,
            "gpu_batch_iterations": 4000,
            "gpu_sync_iterations": 1000,
            "warmup": 200,
            "fresh_prepare_iterations": 256,
            "prepare_warmup": 16,
            "oracle": "independent long-double mathematical reference; atol=rtol=1e-4",
            "legacy": "fixed slot0 Call and Make->instance",
            "modern": "device-default functional, prepare->Plan.run; no numeric legacy slot",
            "prepare": "warm-process fresh object; retain all objects until timer stops; vector insertion included; execution and destruction excluded; first query/prepare recorded separately",
            "modern_comparison": "functional role maps to old Call only in summary, never relabeled in raw; prepare and prepared roles are separate",
        },
        "statistics": "all ten AB/BA paired samples, no removal; same deterministic bootstrap as Add screen; no qualification PASS",
        "environment": {
            k: env[k]
            for k in (
                "OMP_NUM_THREADS",
                "OMP_DYNAMIC",
                "OMP_MAX_ACTIVE_LEVELS",
                "CUDA_VISIBLE_DEVICES",
            )
        },
        "platform": platform.platform(),
        "python": sys.version,
    }
    common.write(args.work / "protocol.json", protocol)
    try:
        common.command([args.compiler, "--version"], args.work, "compiler", env)
        common.command(["lscpu"], args.work, "cpu-environment", env)
        common.command(
            ["ps", "-eo", "pid,psr,pcpu,comm,args"], args.work, "processes-before", env
        )
        common.gpu_environment(args.work, "gpu-before", env)
        artifacts, binaries, environments = {}, {}, {}
        configurations = [
            ("add_old", args.legacy_sdk, args.add_source, False),
            ("add_new", args.candidate_sdk, args.add_source, False),
            ("rms_old", args.legacy_sdk, args.rms_source, False),
            ("rms_new", args.candidate_sdk, args.rms_source, False),
            ("rms_modern", args.candidate_sdk, args.rms_source, True),
        ]
        for label, sdk, source, modern in configurations:
            directory = args.work / label
            directory.mkdir()
            binary = directory / "benchmark"
            runenv = dict(env, LD_LIBRARY_PATH=f"{sdk / 'lib'}:{args.cuda / 'lib64'}")
            build = [
                args.compiler,
                "-std=c++17",
                "-O3",
                "-DNDEBUG",
                "-D_GLIBCXX_USE_CXX11_ABI=0",
            ]
            if label.startswith("rms"):
                build.append("-DINFINIOPS_BENCH_MODERN=" + str(int(modern)))
            build += [
                "-I" + str(sdk / "include"),
                "-I" + str(args.cuda / "include"),
                str(source),
                "-L" + str(sdk / "lib"),
                "-Wl,-rpath," + str(sdk / "lib"),
                "-linfiniops",
                "-linfinirt",
                "-L" + str(args.cuda / "lib64"),
                "-lcudart",
                "-o",
                str(binary),
            ]
            common.command(build, directory, "compile", runenv)
            libraries = loaded_libraries(binary, sdk, directory, runenv)
            artifacts[label] = {
                "binary": str(binary),
                "binary_sha256": common.sha(binary),
                "sdk": str(sdk),
                "source_sha256": common.sha(source),
                "libraries": libraries,
                "environment": {
                    "LD_LIBRARY_PATH": runenv["LD_LIBRARY_PATH"],
                    **protocol["environment"],
                },
            }
            binaries[label], environments[label] = binary, runenv
            smoke_args = [str(binary), "--device", "cpu"]
            smoke_args += (
                ["--smoke", "1"]
                if label.startswith("rms")
                else ["--cpu-iterations", "1000", "--cpu-warmup", "100"]
            )
            smoke = common.command(smoke_args, directory, "cpu-smoke", runenv)
            rows = [json.loads(line) for line in smoke.stdout.splitlines()]
            if label.startswith("rms"):
                rms_metrics(rows, "cpu", modern, True)
            else:
                add_metrics(rows, "cpu", True)
        common.write(args.work / "artifacts.json", artifacts)
        pairs = []
        for index in range(10):
            directory = args.work / f"pair-{index:02d}"
            directory.mkdir()
            pairs.append({})
            order = (
                ["add_old", "add_new", "rms_old", "rms_new", "rms_modern"]
                if index % 2 == 0
                else ["add_new", "add_old", "rms_modern", "rms_new", "rms_old"]
            )
            for label in order:
                common.gpu_environment(directory, label + "-gpu-before", env)
                result = common.command(
                    [str(binaries[label]), "--device", args.device],
                    directory,
                    label,
                    environments[label],
                )
                rows = [json.loads(line) for line in result.stdout.splitlines()]
                common.write(directory / (label + ".raw.json"), rows)
                pairs[-1][label] = (
                    rms_metrics(rows, args.device, label == "rms_modern")
                    if label.startswith("rms")
                    else add_metrics(rows, args.device)
                )
                common.gpu_environment(directory, label + "-gpu-after", env)
            common.write(directory / "metrics.json", pairs[-1])
            print(
                json.dumps(
                    {
                        "completed_pairs": index + 1,
                        "first_pair": pairs[-1] if index == 0 else None,
                    }
                ),
                flush=True,
            )
        # Never let a changed library/source silently inherit the measured hashes.
        for path, digest in protocol["sources"].items():
            if common.sha(path) != digest:
                raise ValueError("benchmark source changed during screening")
        for artifact in artifacts.values():
            if common.sha(artifact["binary"]) != artifact["binary_sha256"]:
                raise ValueError("benchmark binary changed during screening")
            for library in artifact["libraries"].values():
                if common.sha(library["path"]) != library["sha256"]:
                    raise ValueError("loaded SDK library changed during screening")
        report = {
            "status": "SCREEN_COMPLETE",
            "qualification": "NOT_EVALUATED",
            "comparisons": summaries(pairs),
        }
        common.write(args.work / "report.json", report)
        common.gpu_environment(args.work, "gpu-after", env)
        common.command(
            ["ps", "-eo", "pid,psr,pcpu,comm,args"], args.work, "processes-after", env
        )
        print(json.dumps(report), flush=True)
    except Exception as error:
        common.write(
            args.work / "failure.json",
            {"status": "FAILED", "qualification": "NOT_EVALUATED", "error": str(error)},
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in (
        "legacy-sdk",
        "candidate-sdk",
        "cuda",
        "add-source",
        "rms-source",
        "work",
    ):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--compiler", default="g++")
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--gpu", type=int, choices=(1, 2), required=True)
    parser.add_argument("--device", choices=("cpu", "gpu"), required=True)
    options = parser.parse_args()
    for field in (
        "legacy_sdk",
        "candidate_sdk",
        "cuda",
        "add_source",
        "rms_source",
        "work",
    ):
        setattr(options, field, getattr(options, field).resolve())
    screen(options)
