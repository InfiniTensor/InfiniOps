#!/usr/bin/env python3
"""Offline, installed-SDK C++ compile gate against the unmodified fixed InfiniLM.

This is a CPU header/template/source compilation audit. It does not link LM,
build a wheel, execute an operator/model, or qualify a GPU replacement.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys

VERIFICATION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VERIFICATION))

from conformance.inventory import collect_inventory  # noqa: E402
from conformance.sources import (  # noqa: E402
    PROJECTS,
    SourceError,
    _no_symlink,
    check_sources,
    manifest_digest,
    read_lock,
    sha256_file,
    tree_manifest,
    write_json_new,
)

LM_INPUT_PROJECTS = {
    "json": {
        "repository": "nlohmann/json",
        "revision": "5ed07097faa6c50199c4a3b66e5ed37d4fbfccc2",
    },
    "spdlog": {
        "repository": "gabime/spdlog",
        "revision": "88a0e07ad5bb3e2651cd5613530b3f06a15fc400",
    },
}
ORIGINAL_SOURCE = "csrc/runtime/tensor/copy.cc"
SCOPE = "CPU installed-SDK syntax/template/source compilation only"
NEGATIVE_MARKER = "INFINIOPS_LM_AUDIT_NEGATIVE_CONTROL"


def _overlap(left, right):
    return left == right or left in right.parents or right in left.parents


def _environment():
    env = os.environ.copy()
    for key in (
        "CPATH",
        "C_INCLUDE_PATH",
        "CPLUS_INCLUDE_PATH",
        "OBJC_INCLUDE_PATH",
        "LIBRARY_PATH",
        "LD_PRELOAD",
        "GCC_EXEC_PREFIX",
        "COMPILER_PATH",
    ):
        env.pop(key, None)
    env.update(LC_ALL="C", LANG="C", PYTHONDONTWRITEBYTECODE="1")
    return env


def run_command(command, *, cwd, log_prefix, timeout=180):
    """Execute a real command, preserving raw stdout/stderr even on timeout."""
    stdout = Path(str(log_prefix) + ".stdout.log")
    stderr = Path(str(log_prefix) + ".stderr.log")
    timed_out = False
    with stdout.open("xb") as out, stderr.open("xb") as err:
        with subprocess.Popen(
            command,
            cwd=cwd,
            env=_environment(),
            stdout=out,
            stderr=err,
            start_new_session=os.name != "nt",
        ) as process:
            try:
                code = process.wait(timeout=timeout)
            except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
                timed_out = isinstance(error, subprocess.TimeoutExpired)
                if os.name == "nt":
                    process.kill()
                else:
                    os.killpg(process.pid, signal.SIGTERM)
                try:
                    code = process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    if os.name == "nt":
                        process.kill()
                    else:
                        os.killpg(process.pid, signal.SIGKILL)
                    code = process.wait()
                if not timed_out:
                    raise
    return {
        "argv": [str(value) for value in command],
        "cwd": str(cwd),
        "exit_code": code,
        "timed_out": timed_out,
        "stdout": str(stdout),
        "stderr": str(stderr),
        "stdout_sha256": sha256_file(stdout),
        "stderr_sha256": sha256_file(stderr),
    }


def probe_sources(operators, configuration_types):
    """Generate consumers, never declarations/stubs for a missing Ops symbol."""
    names = [*operators, *configuration_types]
    if any(not re.fullmatch(r"[A-Za-z_]\w*", name) for name in names):
        raise ValueError("Invalid symbol from source inventory")
    symbols = "#include <infini/ops.h>\nnamespace required_lm_api {\n"
    for group, values in (("operator", operators), ("config", configuration_types)):
        for name in values:
            symbols += f"using required_{group}_{name} = infini::ops::{name};\n"
    symbols += "}\n"
    submit = """#include "execution/submit.hpp"
void instantiate_fixed_lm_add_submission(
    infinilm::runtime::Runtime& runtime,
    const infinilm::runtime::Tensor& a,
    const infinilm::runtime::Tensor& b,
    const infinilm::runtime::Tensor& out) {
  infinilm::execution::submit<infini::ops::Add>(
      runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
      a, b, 1.0, out);
}
"""
    return {"fixed_lm_add_submit": submit, "required_lm_symbols": symbols}


def _installed_manifest(prefix, package, required_headers):
    prefix = _no_symlink(prefix)
    if not prefix.is_dir():
        raise ValueError(f"Missing installed {package} prefix: {prefix}")
    for relative in required_headers:
        if not (prefix / relative).is_file():
            raise ValueError(f"Missing installed {package} header: {relative}")
    configs = [
        prefix / lib / "cmake" / package / (package + "Config.cmake")
        for lib in ("lib", "lib64")
    ]
    if not any(path.is_file() for path in configs):
        raise ValueError(
            f"{package} requires an installed CMake package, not a development include directory"
        )
    files = tree_manifest(prefix)
    library = {"InfiniOps": "infiniops", "InfiniRT": "infinirt"}[package]
    candidates = []
    for directory in ("lib", "lib64", "bin"):
        for pattern in (
            f"lib{library}.so",
            f"lib{library}.so.*",
            f"lib{library}.dylib",
            f"lib{library}.dll",
            f"{library}.dll",
        ):
            candidates.extend((prefix / directory).glob(pattern))
    if not candidates:
        raise ValueError(f"{package} requires an installed dynamic library")
    libraries = {}
    for path in candidates:
        with path.open("rb") as stream:
            magic = stream.read(4)
        if not (
            magic == b"\x7fELF"
            or magic[:2] == b"MZ"
            or magic
            in (
                b"\xfe\xed\xfa\xce",
                b"\xce\xfa\xed\xfe",
                b"\xfe\xed\xfa\xcf",
                b"\xcf\xfa\xed\xfe",
            )
        ):
            raise ValueError(
                f"{package} dynamic library has an unrecognized binary format: {path}"
            )
        relative = path.relative_to(prefix).as_posix()
        libraries[relative] = files[relative]
    return {
        "prefix": str(prefix),
        "manifest_sha256": manifest_digest(files),
        "files": files,
        "dynamic_libraries": libraries,
        "link_compatibility": "not-tested",
        "revision_provenance": "not-established-by-this-compile-probe",
    }


def validate_compiler_version(evidence):
    text = Path(evidence["stdout"]).read_text(encoding="utf-8", errors="replace")
    first = text.splitlines()[0] if text.splitlines() else ""
    if (
        evidence["exit_code"] != 0
        or evidence["timed_out"]
        or not re.search(r"(?:^|\s|[-/])(?:g\+\+|gcc)(?:[-.\d\s(]|$)", first, re.I)
        or "Free Software Foundation" not in text
    ):
        raise RuntimeError(
            "Compiler must identify itself as GNU GCC/G++; a successful exit alone is insufficient"
        )


def validate_negative_control(evidence):
    diagnostic = Path(evidence["stderr"]).read_text(encoding="utf-8", errors="replace")
    if (
        evidence["exit_code"] <= 0
        or evidence["timed_out"]
        or NEGATIVE_MARKER not in diagnostic
    ):
        raise RuntimeError(
            "Compiler did not reject the deliberately invalid negative-control translation unit"
        )


def _classification(commands):
    if len(commands) != 3:
        return "ERROR"
    if any(row["timed_out"] for row in commands):
        return "ERROR"
    return (
        "COMPILE_COMPATIBLE"
        if all(row["exit_code"] == 0 for row in commands)
        else "NOT_COMPATIBLE"
    )


def missing_symbols(diagnostic, candidates):
    # Match the error's subject, never a "did you mean Config" suggestion.
    pattern = re.compile(
        r"\berror:\s*['‘](?:infini::ops::)?([A-Za-z_]\w*)['’]\s+"
        r"(?:in namespace ['‘]infini::ops['’] does not name a type|"
        r"is not a member of ['‘]infini::ops['’]|has not been declared)"
    )
    return sorted(set(pattern.findall(diagnostic)) & set(candidates))


def audit(args):
    inputs = {
        name: _no_symlink(getattr(args, name))
        for name in (
            "sources",
            "source_lock",
            "deps",
            "deps_lock",
            "ops_prefix",
            "rt_prefix",
        )
    }
    output = _no_symlink(args.output_root)
    if output.exists():
        raise ValueError("output-root must be a new directory")
    if any(_overlap(output, path) for path in inputs.values()):
        raise ValueError(
            "output-root must not overlap any input snapshot, lock, or installed SDK"
        )
    compiler = Path(args.compiler).expanduser().resolve(strict=True)
    if not compiler.is_file():
        raise ValueError("compiler must name an existing executable file")
    if not 1 <= args.timeout <= 1800:
        raise ValueError("timeout must be in 1..1800 seconds per compiler process")
    source_before = check_sources(inputs["sources"], inputs["source_lock"])
    deps_before = check_sources(
        inputs["deps"], inputs["deps_lock"], projects=LM_INPUT_PROJECTS
    )
    if source_before["status"] != "verified" or deps_before["status"] != "verified":
        raise SourceError(
            "Input source or LM dependency snapshot differs from its lock"
        )
    dep_lock = read_lock(inputs["deps_lock"], projects=LM_INPUT_PROJECTS)
    if (
        dep_lock.get("consumer") != PROJECTS["InfiniLM"]
        or dep_lock.get("full_build_chain") is not False
    ):
        raise ValueError(
            "LM inputs lock must identify the fixed consumer and declare its subset scope"
        )
    inventory = collect_inventory(inputs["sources"], inputs["source_lock"])
    summary = inventory["summary"]
    if (
        summary["lm_operator_class_count"] != 53
        or len(summary["configuration_types"]) != 4
    ):
        raise ValueError(
            "Unexpected fixed-LM symbol inventory; review the source lock first"
        )
    sdk_before = {
        "ops": _installed_manifest(
            inputs["ops_prefix"], "InfiniOps", ["include/infini/ops.h"]
        ),
        "rt": _installed_manifest(
            inputs["rt_prefix"],
            "InfiniRT",
            ["include/infini/rt.h", "include/infini/rt/device_guard.h"],
        ),
    }
    for relative in (
        "json/single_include/nlohmann/json.hpp",
        "spdlog/include/spdlog/spdlog.h",
    ):
        if not (inputs["deps"] / relative).is_file():
            raise ValueError(f"Missing frozen LM dependency header: {relative}")
    lm = inputs["sources"] / "InfiniLM"
    original = lm / ORIGINAL_SOURCE
    original_hash = sha256_file(original)
    lock_hashes = {
        name: sha256_file(inputs[name]) for name in ("source_lock", "deps_lock")
    }
    output.mkdir(parents=True)
    report = {
        "format_version": 1,
        "kind": "fixed-lm-installed-sdk-compile-audit",
        "scope": SCOPE,
        "status": "ERROR",
        "sdk_qualified": False,
        "baseline_comparison": "not-run",
        "lm_link_validation": "not-run",
        "wheel_validation": "not-run",
        "gpu_validation": "not-run",
        "model_validation": "not-run",
        "time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host_platform": platform.platform(),
        "lm_revision": PROJECTS["InfiniLM"]["revision"],
        "compiler": str(compiler),
        "compiler_sha256": sha256_file(compiler),
        "audit_tool_sha256": sha256_file(Path(__file__)),
        "source_lock_sha256": lock_hashes["source_lock"],
        "lm_inputs_lock_sha256": lock_hashes["deps_lock"],
        "source_before": source_before,
        "dependencies_before": deps_before,
        "installed_sdks_before": sdk_before,
        "required_operator_classes": summary["lm_operator_classes"],
        "required_configuration_types": summary["configuration_types"],
        "original_lm_source": {"path": ORIGINAL_SOURCE, "sha256": original_hash},
        "probes": [],
    }
    try:
        version = run_command(
            [str(compiler), "--version"],
            cwd=output,
            log_prefix=output / "compiler-version",
            timeout=args.timeout,
        )
        report["compiler_version"] = version
        validate_compiler_version(version)
        negative = output / "negative_control.cc"
        negative.write_text(
            f"#error {NEGATIVE_MARKER}\nint malformed( {{ return 0; }}\n",
            encoding="utf-8",
            newline="\n",
        )
        control = run_command(
            [str(compiler), "-std=c++17", "-fsyntax-only", str(negative)],
            cwd=output,
            log_prefix=output / "negative_control",
            timeout=args.timeout,
        )
        control.update(source=str(negative), source_sha256=sha256_file(negative))
        report["negative_control"] = control
        validate_negative_control(control)
        control["status"] = "REJECTED_AS_EXPECTED"
        probes = probe_sources(
            summary["lm_operator_classes"], summary["configuration_types"]
        )
        units = []
        for name, content in probes.items():
            path = output / (name + ".cc")
            path.write_text(content, encoding="utf-8", newline="\n")
            units.append((name, path, "generated-consumer-of-unmodified-LM"))
        units.append(("original_lm_copy", original, "unchanged-original-LM-source"))
        includes = [
            inputs["ops_prefix"] / "include",
            inputs["rt_prefix"] / "include",
            lm / "csrc",
            inputs["deps"] / "spdlog/include",
            inputs["deps"] / "json/single_include",
        ]
        common = [
            str(compiler),
            "-std=c++17",
            "-fsyntax-only",
            "-fmax-errors=0",
            "-D_GLIBCXX_USE_CXX11_ABI=0",
            "-DUSE_INFINIRT_GRAPH",
            *["-I" + str(path) for path in includes],
        ]
        for name, unit, unit_scope in units:
            evidence = run_command(
                [*common, str(unit)],
                cwd=output,
                log_prefix=output / name,
                timeout=args.timeout,
            )
            evidence.update(
                name=name,
                unit_scope=unit_scope,
                source=str(unit),
                source_sha256=sha256_file(unit),
            )
            diagnostic = Path(evidence["stderr"]).read_text(
                encoding="utf-8", errors="replace"
            )
            evidence["missing_symbol_diagnostic_hints"] = missing_symbols(
                diagnostic,
                [*summary["lm_operator_classes"], *summary["configuration_types"]],
            )
            report["probes"].append(evidence)
        report["status"] = _classification(report["probes"])
    except (OSError, RuntimeError, ValueError) as error:
        report["error"] = str(error)
    finally:
        try:
            report["source_after"] = check_sources(
                inputs["sources"], inputs["source_lock"]
            )
            report["dependencies_after"] = check_sources(
                inputs["deps"], inputs["deps_lock"], projects=LM_INPUT_PROJECTS
            )
            report["installed_sdks_unchanged"] = all(
                tree_manifest(inputs[name + "_prefix"]) == sdk_before[name]["files"]
                for name in ("ops", "rt")
            )
            report["input_locks_unchanged"] = all(
                sha256_file(inputs[name]) == digest
                for name, digest in lock_hashes.items()
            )
            report["original_lm_source_unchanged"] = (
                sha256_file(original) == original_hash
            )
            if (
                report["source_after"]["status"] != "verified"
                or report["dependencies_after"]["status"] != "verified"
                or not report["installed_sdks_unchanged"]
                or not report["input_locks_unchanged"]
                or not report["original_lm_source_unchanged"]
            ):
                report["status"] = "INVALID"
                report["error"] = (
                    "A locked source, dependency, or installed SDK changed during the audit"
                )
        except (OSError, ValueError) as error:
            report["status"], report["error"] = "INVALID", str(error)
        write_json_new(output / "report.json", report)
    return report


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--sources", type=Path, default=VERIFICATION / ".cache/sources")
    result.add_argument(
        "--source-lock", type=Path, default=VERIFICATION / "baseline/stack.lock.json"
    )
    result.add_argument(
        "--deps", type=Path, default=VERIFICATION / ".cache/lm-deps-sources"
    )
    result.add_argument(
        "--deps-lock",
        type=Path,
        default=VERIFICATION / "baseline/lm-build-inputs.lock.json",
    )
    result.add_argument("--ops-prefix", type=Path, required=True)
    result.add_argument("--rt-prefix", type=Path, required=True)
    result.add_argument("--compiler", required=True)
    result.add_argument("--output-root", type=Path, required=True)
    result.add_argument("--timeout", type=int, default=180)
    return result


def main(argv=None):
    try:
        report = audit(parser().parse_args(argv))
        print(
            json.dumps(
                {
                    "status": report["status"],
                    "scope": SCOPE,
                    "sdk_qualified": False,
                    "probes": [
                        {
                            key: row[key]
                            for key in (
                                "name",
                                "exit_code",
                                "timed_out",
                                "missing_symbol_diagnostic_hints",
                            )
                        }
                        for row in report["probes"]
                    ],
                },
                indent=2,
            )
        )
        return 0 if report["status"] == "COMPILE_COMPATIBLE" else 1
    except (OSError, ValueError) as error:
        print(
            json.dumps(
                {"status": "INVALID", "sdk_qualified": False, "error": str(error)}
            ),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
