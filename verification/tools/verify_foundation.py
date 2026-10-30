"""Build the CPU foundation on a Linux host; never qualifies A100 inference."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conformance.io import write_json
from conformance.sources import check_sources, sha256_file


def verify(args):
    root = Path(__file__).resolve().parents[1]
    sources = args.sources.resolve()
    work = args.work.resolve()
    if (
        work == sources
        or sources in work.parents
        or work == args.next_source.resolve()
        or args.next_source.resolve() in work.parents
    ):
        raise ValueError("Build output must be outside the source trees")
    if (
        check_sources(sources, root / "baseline/stack.lock.json")["status"]
        != "verified"
    ):
        raise ValueError("Source integrity failed")
    work.mkdir(parents=True, exist_ok=False)
    report = {
        "schema_version": 1,
        "scope": "Linux CPU foundation only",
        "sdk_qualified": False,
        "status": "RUNNING",
        "source_lock_sha256": sha256_file(root / "baseline/stack.lock.json"),
        "commands": [],
    }
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    for name in (
        "LD_PRELOAD",
        "PYTHONPATH",
        "CMAKE_PREFIX_PATH",
        "CPATH",
        "CPLUS_INCLUDE_PATH",
    ):
        environment.pop(name, None)

    def run(command, cwd=work):
        log = work / f"command-{len(report['commands']):02}.log"
        with log.open("x", encoding="utf-8") as stream:
            result = subprocess.run(
                [str(c) for c in command],
                cwd=cwd,
                env=environment,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=1800,
            )
        report["commands"].append(
            {
                "argv": [str(c) for c in command],
                "returncode": result.returncode,
                "log": log.name,
                "log_sha256": sha256_file(log),
            }
        )
        print(json.dumps(report["commands"][-1]), flush=True)
        if result.returncode:
            raise RuntimeError(f"Command failed; see {log}")

    try:
        run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=root,
        )
        run(
            [
                sys.executable,
                "-B",
                "-m",
                "unittest",
                "discover",
                "-s",
                "tests",
                "-p",
                "test_*.py",
                "-v",
            ],
            cwd=args.next_source.resolve(),
        )
        rt_source = work / "rt-source"
        shutil.copytree(sources / "InfiniRT", rt_source)
        prefix = work / "rt-prefix"
        run(
            [
                args.cmake,
                "-S",
                rt_source,
                "-B",
                work / "rt-build",
                "-G",
                "Ninja",
                f"-DCMAKE_MAKE_PROGRAM={args.ninja}",
                f"-DCMAKE_CXX_COMPILER={args.compiler}",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DWITH_CPU=ON",
                "-DWITH_NVIDIA=OFF",
                "-DAUTO_DETECT_DEVICES=OFF",
                "-DCMAKE_INSTALL_LIBDIR=lib",
                f"-DCMAKE_INSTALL_PREFIX={prefix}",
            ]
        )
        run([args.cmake, "--build", work / "rt-build", "--parallel", "4"])
        run([args.cmake, "--install", work / "rt-build"])
        run(
            [
                sys.executable,
                "-B",
                args.next_source.resolve() / "tools/verify_sdk.py",
                "--cmake",
                args.cmake,
                "--ninja",
                args.ninja,
                "--compiler",
                args.compiler,
                "--rt-prefix",
                prefix,
                "--rt-source",
                sources / "InfiniRT",
                "--rt-source-manifest",
                root / "baseline/stack.lock.json",
                "--work",
                work / "sdk-integration",
                "--report",
                work / "sdk-integration.json",
            ]
        )
        if (
            check_sources(sources, root / "baseline/stack.lock.json")["status"]
            != "verified"
        ):
            raise RuntimeError("Build modified the frozen sources")
        report["status"] = "PASS"
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        report.update(status="FAIL", error=str(error))
    write_json(work / "foundation-report.json", report)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--next-source", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument(
        "--cmake", default=shutil.which("cmake"), required=not shutil.which("cmake")
    )
    parser.add_argument(
        "--ninja", default=shutil.which("ninja"), required=not shutil.which("ninja")
    )
    parser.add_argument(
        "--compiler", default=shutil.which("g++"), required=not shutil.which("g++")
    )
    raise SystemExit(verify(parser.parse_args()))
