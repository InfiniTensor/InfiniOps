"""Fresh installed-only graph validation. No SDK/source mutation or perf claim."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from compare import compare, read_log


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy-sdk", type=Path, required=True)
    parser.add_argument("--candidate-sdk", type=Path, required=True)
    parser.add_argument("--candidate-sha256", required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--cuda", type=Path, default=Path("/usr/local/cuda-12.9"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--external-provider", default="")
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    args.work.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    for name in ["LD_PRELOAD", "LD_LIBRARY_PATH", "CMAKE_PREFIX_PATH"]:
        env.pop(name, None)
    report = {
        "status": "RUNNING",
        "sdk_qualified": False,
        "scope": "single-stream mixed CUDA Graph functional protocol; no performance qualification",
        "commands": [],
        "python_optimize": sys.flags.optimize,
        "pythonoptimize_environment": os.environ.get("PYTHONOPTIMIZE"),
        "sources": {
            path.name: digest(path)
            for path in sorted(source.iterdir())
            if path.is_file()
        },
        "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
        "external": "PENDING: no host-aggregated external provider requested",
        "observations": {},
        "comparisons": [],
    }

    def save():
        (args.work / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    def command(name, argv):
        started = time.monotonic()
        log = args.work / (name + ".log")
        with log.open("xb") as stream:
            result = subprocess.run(
                [str(item) for item in argv],
                stdout=stream,
                stderr=subprocess.STDOUT,
                env=env,
            )
        report["commands"].append(
            {
                "name": name,
                "argv": [str(item) for item in argv],
                "returncode": result.returncode,
                "elapsed_seconds": time.monotonic() - started,
                "log_sha256": digest(log),
            }
        )
        save()
        if result.returncode:
            raise RuntimeError(f"{name} failed; see {log}")
        return log

    try:
        old_hash = digest(args.legacy_sdk / "lib/libinfiniops.so")
        new_hash = digest(args.candidate_sdk / "lib/libinfiniops.so")
        if not (
            old_hash
            == "28b6b61a66fa83688a79a613b33ddaf69b56e9acc9b7da2685d9666742e9ac1a"
        ):
            raise AssertionError()
        if not (new_hash == args.candidate_sha256):
            raise AssertionError("candidate installed DSO hash mismatch")
        report["installed_ops_sha256"] = {"old": old_hash, "candidate": new_hash}
        command(
            "gpu-identity",
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,pci.bus_id",
                "--format=csv,noheader",
            ],
        )
        command(
            "gpu-processes-before",
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid",
                "--format=csv,noheader",
            ],
        )
        for label, sdk, modern in [
            ("old", args.legacy_sdk, False),
            ("candidate", args.candidate_sdk, True),
        ]:
            build = args.work / (label + "-build")
            command(
                label + "-configure",
                [
                    "cmake",
                    "-S",
                    source,
                    "-B",
                    build,
                    "-G",
                    "Ninja",
                    "-DCMAKE_BUILD_TYPE=Release",
                    "-DCMAKE_CXX_COMPILER=/usr/bin/g++",
                    "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
                    f"-DCMAKE_PREFIX_PATH={sdk}",
                    f"-DCUDAToolkit_ROOT={args.cuda}",
                    f"-DGRAPH_DEVICE={args.device}",
                    f"-DGRAPH_ENABLE_MODERN={'ON' if modern else 'OFF'}",
                    f"-DGRAPH_LEGACY_ABI0={'OFF' if modern else 'ON'}",
                ],
            )
            command(label + "-build", ["cmake", "--build", build, "--parallel", "2"])
            executable = build / "installed_mixed_graph"
            report.setdefault("binaries", {})[label] = digest(executable)
            command(label + "-ldd", ["ldd", executable])
            modes = ["legacy", "modern"] if modern else ["legacy"]
            if modern and args.external_provider:
                modes.append("external")
            for mode in modes:
                for capture in ["relaxed", "thread-local"]:
                    for invocation in ["saved-fields", "explicit-handle"]:
                        name = f"{label}-{mode}-{capture}-{invocation}"
                        argv = [
                            executable,
                            "--mode",
                            mode,
                            "--capture-mode",
                            capture,
                            "--invocation",
                            invocation,
                            "--device",
                            args.device,
                        ]
                        if mode == "external":
                            argv += ["--provider", args.external_provider]
                        log = command(name, argv)
                        parsed = read_log(log)
                        for library in parsed["libraries"]:
                            path = Path(library).resolve()
                            if not (path.is_relative_to(sdk.resolve())):
                                raise AssertionError(f"foreign loaded SDK: {path}")
                        report["observations"][name] = {
                            "protocol": parsed["success"],
                            "graph": parsed["graph"],
                            "loaded_libraries": {
                                path: digest(path) for path in parsed["libraries"]
                            },
                        }
                        save()
            command(
                label + "-negative-controls",
                [
                    "ctest",
                    "--test-dir",
                    build,
                    "--output-on-failure",
                    "-R",
                    "negative",
                    "-j",
                    "1",
                ],
            )
        for capture in ["relaxed", "thread-local"]:
            for invocation in ["saved-fields", "explicit-handle"]:
                tail = f"legacy-{capture}-{invocation}.log"
                report["comparisons"].append(
                    compare(
                        args.work / ("old-" + tail), args.work / ("candidate-" + tail)
                    )
                )
        if args.external_provider:
            report["external"] = {
                "provider": args.external_provider,
                "registry": "installed host global",
                "status": "VERIFIED",
            }
        if not (digest(args.legacy_sdk / "lib/libinfiniops.so") == old_hash):
            raise AssertionError()
        if not (digest(args.candidate_sdk / "lib/libinfiniops.so") == new_hash):
            raise AssertionError()
        report["status"] = "MIXED_GRAPH_PROTOCOL_VERIFIED"
        save()
    except BaseException as error:
        report["status"] = "FAILED"
        report["error"] = repr(error)
        save()
        raise
    print(
        json.dumps(
            {"status": report["status"], "report": str(args.work / "report.json")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
