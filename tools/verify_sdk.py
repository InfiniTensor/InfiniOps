#!/usr/bin/env python3
"""Fresh, exclusive evidence for the CPU SDK slice. Never overwrites a PASS.

Source/header identity and installed binary identity are reported separately;
this tool does not prove an existing binary's source-to-build provenance.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import traceback

from rt_provenance import binary_hashes, verify_installed, verify_source


def publish_new(path, value):
    """Publish complete bytes with an exclusive same-filesystem hard link."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".sdk-report-", dir=path.parent
    ) as directory:
        staged = Path(directory) / "complete.json"
        with staged.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(staged, path)


def perform(args, evidence):
    source = Path(__file__).resolve().parents[1]
    work = args.work.resolve()
    rt = args.rt_prefix.resolve()
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for key in (
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "CMAKE_PREFIX_PATH",
        "CPATH",
        "CPLUS_INCLUDE_PATH",
        "LIBRARY_PATH",
        "CMAKE_TOOLCHAIN_FILE",
        "CXXFLAGS",
        "CPPFLAGS",
        "LDFLAGS",
        "PYTHONPATH",
    ):
        env.pop(key, None)

    def run(command, extra_bins=()):
        local_env = env.copy()
        paths = [str(p) for p in extra_bins] + [
            str(rt / "bin"),
            str(Path(args.compiler).parent),
        ]
        local_env["PATH"] = os.pathsep.join(paths + [local_env.get("PATH", "")])
        if os.name != "nt":
            local_env["LD_LIBRARY_PATH"] = os.pathsep.join(
                [str(p) for p in extra_bins] + [str(rt / "lib")]
            )
        command = [str(v) for v in command]
        log = work / f"command-{len(evidence):03}.log"
        with log.open("x", encoding="utf-8", newline="\n") as stream:
            result = subprocess.run(
                command,
                env=local_env,
                cwd=work,
                text=True,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=1800,
            )
        output = log.read_text(encoding="utf-8")
        print(output, end="")
        evidence.append(
            {
                "command": command,
                "exit_code": result.returncode,
                "log": log.name,
                "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
            }
        )
        if result.returncode:
            raise RuntimeError(f"command failed: {command[0]}; see {log}")
        return output

    provenance = verify_installed(args, work, run)

    def configure(src, build, prefixes, extra=()):
        run(
            [
                args.cmake,
                "-S",
                src,
                "-B",
                build,
                "-G",
                "Ninja",
                f"-DCMAKE_MAKE_PROGRAM={Path(args.ninja).as_posix()}",
                f"-DCMAKE_CXX_COMPILER={Path(args.compiler).as_posix()}",
                f"-DPython3_EXECUTABLE={Path(sys.executable).as_posix()}",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DCMAKE_INSTALL_LIBDIR=lib",
                "-DCMAKE_PREFIX_PATH=" + ";".join(p.as_posix() for p in prefixes),
                *extra,
            ]
        )
        run([args.cmake, "--build", build, "--parallel", "4"])

    def fingerprint():
        selected = [source / "CMakeLists.txt"]
        for folder in (
            "include",
            "src",
            "contracts",
            "providers",
            "tools",
            "tests",
            "examples",
            "cmake",
        ):
            selected.extend(
                p
                for p in (source / folder).rglob("*")
                if p.is_file() and "__pycache__" not in p.parts
            )
        return {
            str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in selected
        }

    before = fingerprint()
    base = work / "base"
    sdk = work / "sdk"
    configure(
        source,
        base,
        [rt],
        [f"-DCMAKE_INSTALL_PREFIX={sdk.as_posix()}", "-DBUILD_TESTING=ON"],
    )
    suffix = ".exe" if os.name == "nt" else ""
    output = run([base / ("infiniops_runtime_tests" + suffix)], [base])
    if "PASS shared_cases=4 " not in output:
        raise RuntimeError("base shared suite did not fully execute")
    run([sys.executable, "-B", source / "tests/test_codegen.py"])
    run([sys.executable, "-B", source / "tests/test_verify_sdk.py"])
    run([args.cmake, "--install", base])
    consumer = work / "consumer"
    configure(source / "tests/installed_consumer", consumer, [sdk, rt])
    run([consumer / ("installed_consumer" + suffix)], [sdk / "bin", sdk / "lib"])
    package = work / "external-package"
    package.mkdir()
    provider = package / "add_reverse.cc"
    shutil.copyfile(source / "examples/external_provider/add_reverse.cc", provider)
    if sorted(p.name for p in package.iterdir()) != ["add_reverse.cc"]:
        raise RuntimeError(
            "external package must consist of exactly one implementation file"
        )
    sdk_consumer = work / "provider-consumer"
    configure(
        source / "tests/provider_consumer",
        sdk_consumer,
        [sdk, rt],
        [f"-DPROVIDER_SOURCE={provider.as_posix()}"],
    )
    run([sdk_consumer / ("provider_consumer" + suffix)], [sdk / "bin", sdk / "lib"])
    extended = work / "extended"
    configure(
        source,
        extended,
        [rt],
        [f"-DINFINIOPS_PROVIDER_PATHS={package.as_posix()}", "-DBUILD_TESTING=ON"],
    )
    output = run([extended / ("infiniops_runtime_tests" + suffix)], [extended])
    if "PASS shared_cases=8 " not in output or "external.cpu.add.reverse" not in output:
        raise RuntimeError("both providers did not execute the complete shared suite")
    after = fingerprint()
    if before != after:
        raise RuntimeError(
            "core/contract/shared suite changed during source-provider integration"
        )
    verify_source(args.rt_source.resolve(), args.rt_source_manifest.resolve())
    if binary_hashes(rt) != provenance["actual_installed_binary_sha256"]:
        raise RuntimeError("installed RT binary changed during verification")
    return {
        "status": "passed",
        "scope": "S1 CPU float32 Add only; not LM replacement",
        "rt_provenance": provenance,
        "infini_rt_prefix": str(rt),
        "compiler": args.compiler,
        "base_shared_cases": 4,
        "extended_shared_cases": 8,
        "external_package_files": ["add_reverse.cc"],
        "core_edits": 0,
        "source_sha256": after,
        "commands": evidence,
    }


def verify(args):
    args.work = args.work.resolve()
    args.report = args.report.resolve()
    if args.work.exists():
        raise FileExistsError(f"work directory must be new: {args.work}")
    if args.report.exists():
        raise FileExistsError(f"report must be new: {args.report}")
    if (
        args.report == args.work
        or args.work in args.report.parents
        or args.report in args.work.parents
    ):
        raise ValueError("report and work paths must not overlap")
    for protected in (args.rt_source.resolve(), args.rt_prefix.resolve()):
        if any(
            output == protected or protected in output.parents
            for output in (args.work, args.report)
        ):
            raise ValueError("work and report must not be inside the RT inputs")
    args.work.mkdir(parents=True, exist_ok=False)
    evidence = []
    try:
        result = perform(args, evidence)
    except BaseException as error:
        log = args.work / "failure.log"
        log.write_text(traceback.format_exc(), encoding="utf-8")
        publish_new(
            args.report,
            {
                "status": "failed",
                "scope": "S1 CPU float32 Add only",
                "error": str(error),
                "failure_log": str(log),
                "commands": evidence,
            },
        )
        raise
    publish_new(args.report, result)
    print(f"PASS reproducible SDK integration: {args.report}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cmake", required=True)
    parser.add_argument("--ninja", required=True)
    parser.add_argument("--compiler", required=True)
    parser.add_argument("--rt-prefix", type=Path, required=True)
    parser.add_argument("--rt-source", type=Path, required=True)
    parser.add_argument("--rt-source-manifest", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    verify(parser.parse_args())
