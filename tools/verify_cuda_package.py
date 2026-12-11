#!/usr/bin/env python3
"""Installed-only CUDA source package evidence, never a whole SDK qualification."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import traceback


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(root):
    result = {}
    for path in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
        if path.is_symlink():
            # Installed shared-library symlinks are part of the input identity.
            result[path.relative_to(root).as_posix()] = {"symlink": os.readlink(path)}
        elif path.is_file() and "__pycache__" not in path.parts:
            result[path.relative_to(root).as_posix()] = {"sha256": digest(path)}
    return result


def assert_new_work(work, protected):
    work = work.resolve()
    if work.exists():
        raise FileExistsError(f"evidence directory must be new: {work}")
    for item in protected:
        item = item.resolve()
        if work == item or work in item.parents or item in work.parents:
            raise ValueError("evidence directory must not overlap an input")


def single_file_variant(package):
    """Existing contract, one new CUDA TU, derived from separately audited inputs."""
    names = ("launch.h", "launch_config.cc", "rms_kernel.cu", "rms_norm.cc")
    fragments = []
    inputs = {}
    for name in names:
        path = package / "providers" / name
        inputs[name] = digest(path)
        fragments.append(
            path.read_text()
            .replace('#include "launch.h"', "")
            .replace("#pragma once", "")
        )
    body = "\n".join(fragments).replace("external_rms", "external_single_rms")
    body = body.replace(
        "external.nvidia.rms_norm.f32", "external.nvidia.rms_norm.single"
    )
    body = body.replace(
        "external_nvidia_rms_norm_f32", "external_nvidia_rms_norm_single"
    )
    return body, inputs


def verify(args):
    source = Path(__file__).resolve().parents[1] / "examples/external_cuda"
    sdk, rt, work = args.sdk.resolve(), args.rt_prefix.resolve(), args.work.resolve()
    if args.host_provider_count < 1:
        raise ValueError("host provider count must be positive")
    assert_new_work(work, (source, sdk, rt))
    for path in (
        sdk / "include/infini/ops/contracts/rms_norm.h",
        sdk / "share/InfiniOps/suites/rms_norm.json",
        sdk / "lib/libinfiniops.so",
        rt / "lib/libinfinirt.so",
    ):
        if not path.is_file():
            raise FileNotFoundError(f"required real installed NVIDIA SDK input: {path}")
    work.mkdir(parents=True)
    commands = []
    report = {
        "status": "FAILED",
        "sdk_qualified": False,
        "scope": "installed CUDA float32 RMS source package, explicit local registry",
        "cuda_visible_devices": args.cuda_visible_devices,
        "host_contains_external_package": args.expect_host_external,
        "expected_host_provider_count": args.host_provider_count
        if args.expect_host_external
        else 0,
        "commands": commands,
    }
    env = os.environ.copy()
    for key in (
        "LD_PRELOAD",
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
    env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        map(str, [sdk / "lib", rt / "lib", *args.library_dir])
    )

    def run(command, expected=0):
        command = list(map(str, command))
        log = work / f"command-{len(commands):03}.log"
        with log.open("x", encoding="utf-8") as stream:
            result = subprocess.run(
                command,
                cwd=work,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=600,
            )
        record = {
            "command": command,
            "exit_code": result.returncode,
            "log": log.name,
            "log_sha256": digest(log),
        }
        commands.append(record)
        if (expected == 0 and result.returncode != 0) or (
            expected != 0 and result.returncode == 0
        ):
            raise RuntimeError(f"unexpected command result; inspect {log}")
        return log.read_text(encoding="utf-8", errors="replace")

    try:
        before = {
            "sdk": fingerprint(sdk),
            "rt": fingerprint(rt),
            "example": fingerprint(source),
        }
        package = work / "external-package"
        shutil.copytree(source, package, ignore=shutil.ignore_patterns("__pycache__"))
        build = work / "consumer-build"
        run(
            [
                args.cmake,
                "-S",
                package / "consumer",
                "-B",
                build,
                "-G",
                "Ninja",
                f"-DCMAKE_MAKE_PROGRAM={args.ninja}",
                f"-DCMAKE_CXX_COMPILER={args.compiler}",
                f"-DCMAKE_CUDA_COMPILER={args.cuda_compiler}",
                f"-DPython3_EXECUTABLE={sys.executable}",
                f"-DCMAKE_PREFIX_PATH={sdk};{rt}",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
                "-DCMAKE_CUDA_ARCHITECTURES=80",
            ]
        )
        executable = build / "external_cuda_consumer"

        def build_run(count):
            run([args.cmake, "--build", build, "--parallel", "4"])
            output = run(
                [executable, count]
                + (
                    ["host", args.host_provider_count]
                    if args.expect_host_external
                    else []
                )
            )
            marker = f"PASS external_cuda providers={count} shared_cases={4 * count} dtype=float32 qualification=false"
            if marker not in output:
                raise RuntimeError("not every installed public case executed")
            if f"PASS external_cuda empty_cases={2 * count}" not in output:
                raise RuntimeError("empty batch/head cases did not execute")
            if (
                args.expect_host_external
                and f"PASS host_external providers={args.host_provider_count} shared_cases={4 * args.host_provider_count} explicit_policy=true"
                not in output
            ):
                raise RuntimeError(
                    "aggregated host provider did not execute all public cases"
                )
            if (
                args.expect_host_external
                and f"PASS host_external empty_cases={2 * args.host_provider_count}"
                not in output
            ):
                raise RuntimeError(
                    "aggregated host empty batch/head cases did not execute"
                )

        build_run(1)
        loaded = run(["/usr/bin/ldd", executable])
        resolutions = dict(
            re.findall(
                r"^\s*(libinfiniops\.so|libinfinirt\.so)\s+=>\s+(\S+)",
                loaded,
                re.MULTILINE,
            )
        )
        if set(resolutions) != {"libinfiniops.so", "libinfinirt.so"}:
            raise RuntimeError("missing installed Ops/RT dynamic resolution")
        for name, value in resolutions.items():
            if Path(value).resolve() not in {
                (sdk / "lib" / name).resolve(),
                (rt / "lib" / name).resolve(),
            }:
                raise RuntimeError(
                    "consumer resolved a library outside the selected SDKs"
                )
        report["resolved_libraries"] = {
            name: {"path": value, "sha256": digest(Path(value))}
            for name, value in resolutions.items()
        }
        compile_commands = json.loads((build / "compile_commands.json").read_text())
        by_name = {Path(entry["file"]).name: entry for entry in compile_commands}
        for filename in ("rms_norm.cc", "rms_kernel.cu", "launch_config.cc"):
            if filename not in by_name:
                raise RuntimeError(
                    f"package translation unit was not compiled: {filename}"
                )
        if "EXTERNAL_RMS_THREADS=64" not in by_name["launch_config.cc"]["command"]:
            raise RuntimeError("private dependency target did not reach the helper")
        if "nvcc" not in by_name["rms_kernel.cu"]["command"]:
            raise RuntimeError("CUDA implementation did not use the CUDA compiler")
        shutil.copyfile(
            build / "compile_commands.json", work / "initial-compile-commands.json"
        )
        # Existing contract, exactly one new .cu implementation: no CMake,
        # declaration or test changes, including its kernel/launcher/anchor.
        original = package / "providers/rms_norm.cc"
        extra = package / "providers/rms_norm_single.cu"
        body, derivation = single_file_variant(package)
        extra.write_text(body, encoding="utf-8")
        report["single_file_implementation"] = {
            "file": extra.name,
            "sha256": digest(extra),
            "derived_from_sha256": derivation,
        }
        build_run(2)
        single_commands = json.loads((build / "compile_commands.json").read_text())
        single_commands = [
            entry for entry in single_commands if Path(entry["file"]).name == extra.name
        ]
        if len(single_commands) != 1 or "nvcc" not in single_commands[0]["command"]:
            raise RuntimeError(
                "new one-file CUDA implementation was not compiled by NVCC"
            )
        shutil.copyfile(
            build / "compile_commands.json", work / "single-file-compile-commands.json"
        )
        extra.unlink()
        build_run(1)
        original_bytes = original.read_bytes()
        original.unlink()
        output = run([args.cmake, "--build", build, "--parallel", "4"], expected=1)
        if "no provider registration anchor" not in output:
            raise RuntimeError("missing provider was not rejected by assembly")
        original.write_bytes(original_bytes)
        build_run(1)
        after = {
            "sdk": fingerprint(sdk),
            "rt": fingerprint(rt),
            "example": fingerprint(source),
        }
        if after != before:
            raise RuntimeError("installed input or original source example changed")
        report.update(
            status="VERIFIED_SOURCE_PACKAGE",
            inputs=before,
            installed_only=True,
            dtype_domain=["float32"],
            shared_cases_per_provider=4,
            empty_cases_per_provider=2,
            no_central_cmake_edits=True,
            add_remove_automatic_reconfigure=True,
            missing_anchor_rejected=True,
            recovery_after_removal=True,
        )
    except BaseException as error:
        report["error"] = str(error)
        (work / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        (work / "report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--rt-prefix", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--cuda-visible-devices", required=True)
    parser.add_argument("--expect-host-external", action="store_true")
    parser.add_argument("--host-provider-count", type=int, default=1)
    parser.add_argument("--library-dir", action="append", type=Path, default=[])
    parser.add_argument("--cmake", default="cmake")
    parser.add_argument("--ninja", default="/usr/bin/ninja")
    parser.add_argument("--compiler", default="/usr/bin/g++")
    parser.add_argument("--cuda-compiler", default="/usr/local/cuda/bin/nvcc")
    print(
        json.dumps(
            {
                k: v
                for k, v in verify(parser.parse_args()).items()
                if k in ("status", "scope", "sdk_qualified")
            }
        )
    )
