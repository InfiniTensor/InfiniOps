#!/usr/bin/env python3
"""Offline, installed-SDK C++ compile gate against the unmodified fixed InfiniLM.

All production csrc C++ translation units are attempted, including units whose
Ops dependency is indirect or not found lexically. Missing pybind/Python/CCL
inputs are explicit blockers, never successful exclusions. Native test sources
are inventoried separately. This remains a syntax/template audit: no linking,
wheel, operator/model execution, or GPU replacement qualification.
"""

from __future__ import annotations

import argparse
from collections import Counter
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

from conformance.inventory import collect_inventory, mask_cpp  # noqa: E402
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
SCOPE = "All fixed-LM production C++ TUs; installed-SDK syntax/template audit only"
NEGATIVE_MARKER = "INFINIOPS_LM_AUDIT_NEGATIVE_CONTROL"
TU_SUFFIXES = {".cc", ".cpp", ".cxx", ".cu", ".c"}
SOURCE_SUFFIXES = TU_SUFFIXES | {".h", ".hpp", ".cuh", ".hh", ".inc"}
PROBE_NAMES = {"fixed_lm_add_submit", "required_lm_symbols"}


def discover_translation_units(lm_root):
    """Inventory the fixed xmake production source union, not a grep subset.

    Include closure is conservative lexical evidence (all conditional branches),
    not an AST/preprocessor dependency proof, and never controls compile coverage.
    """
    root = Path(lm_root).resolve()
    csrc = root / "csrc"
    if not csrc.is_dir():
        raise ValueError("Missing fixed LM csrc directory")
    nodes = {}
    for path in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
        if not path.is_file() or path.suffix not in SOURCE_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8")
        includes = re.findall(
            r'^\s*#\s*include\s*([<"])([^>"\n]+)[>"]',
            mask_cpp(text, strings=False),
            re.M,
        )
        local, external = set(), set()
        for delimiter, name in includes:
            choices = ([path.parent / name] if delimiter == '"' else []) + [csrc / name]
            resolved = next(
                (
                    p.resolve()
                    for p in choices
                    if p.is_file() and p.resolve().is_relative_to(root)
                ),
                None,
            )
            if resolved is not None:
                local.add(resolved)
            else:
                external.add(name)
        nodes[path.resolve()] = {
            "local": local,
            "external": external,
            "direct_ops": bool(re.search(r"\binfini\s*::\s*ops\b", mask_cpp(text)))
            or any(
                name == "infini/ops.h" or name.startswith("infini/ops/")
                for _, name in includes
            ),
        }
    production, excluded = [], []
    for path in sorted(
        (p for p in nodes if p.suffix in TU_SUFFIXES),
        key=lambda p: p.relative_to(root).as_posix(),
    ):
        relative = path.relative_to(root).as_posix()
        record = {"path": relative, "source_sha256": sha256_file(path)}
        if not path.is_relative_to(csrc):
            record.update(
                status="OUT_OF_SCOPE",
                reason="Outside csrc: standalone tests/examples are not either production xmake target",
            )
            excluded.append(record)
            continue
        # This recipe matches the pinned xmake.lua production add_files patterns.
        if path.suffix not in {".cc", ".cpp"}:
            raise ValueError(f"Unclassified production source extension: {relative}")
        runtime = (
            path.suffix == ".cc"
            and path.parent in (csrc / "runtime", csrc / "runtime/tensor")
        ) or relative in (
            "csrc/execution/trace/op_trace.cc",
            "csrc/execution/graph/graph.cc",
        )
        if path.is_relative_to(csrc / "runtime") and not runtime:
            raise ValueError(
                f"Source excluded by production xmake runtime patterns: {relative}"
            )
        visited, pending = set(), [path]
        external, ops_sources = set(), set()
        while pending:
            node = pending.pop()
            if node in visited:
                continue
            visited.add(node)
            if node not in nodes:
                continue
            info = nodes[node]
            external.update(info["external"])
            if info["direct_ops"]:
                ops_sources.add(node.relative_to(root).as_posix())
            pending.extend(info["local"] - visited)
        direct = nodes[path]["direct_ops"]
        record.update(
            target="infinilm_runtime" if runtime else "_infinilm",
            defines=["USE_INFINIRT_GRAPH"] if runtime else [],
            ops_dependency="direct"
            if direct
            else "transitive"
            if ops_sources
            else "no-literal-reference-found",
            ops_reference_files=sorted(ops_sources),
            external_includes=sorted(external),
            local_include_closure=sorted(
                p.relative_to(root).as_posix() for p in visited
            ),
        )
        production.append(record)
    if not production:
        raise ValueError("No production translation units discovered")
    return {
        "discovery": "all csrc .cc/.cpp matched to pinned xmake production targets; lexical closure annotates only",
        "xmake_sha256": sha256_file(root / "xmake.lua"),
        "production": production,
        "out_of_scope": excluded,
        "summary": {
            "production_count": len(production),
            "out_of_scope_count": len(excluded),
            "by_target": dict(Counter(row["target"] for row in production)),
            "by_ops_dependency": dict(
                Counter(row["ops_dependency"] for row in production)
            ),
        },
    }


def missing_dependency_headers(diagnostic):
    missing = re.findall(
        r"fatal error:\s*([^\n]+?): No such file or directory", diagnostic
    )
    return sorted(
        set(
            name.strip()
            for name in missing
            if (
                name.strip().startswith(
                    ("pybind11/", "infiniccl/", "nlohmann/", "spdlog/", "fmt/", "cuda/")
                )
                or name.strip()
                in {
                    "Python.h",
                    "pyconfig.h",
                    "cuda.h",
                    "cuda_runtime.h",
                    "cuda_runtime_api.h",
                    "nccl.h",
                }
            )
        )
    )


def compilation_outcome(evidence, diagnostic, candidates):
    """Classify actual compiler evidence; missing Ops is never a benign skip."""
    if evidence.get("timed_out"):
        return "TIMEOUT"
    code = evidence.get("exit_code")
    if type(code) is not int or code < 0:
        return "ERROR"
    if code == 0:
        return "PASS"
    if missing_symbols(diagnostic, candidates) or any(
        re.search(r"\berror:", line) and "fatal error:" not in line
        for line in diagnostic.splitlines()
    ):
        return "COMPILE_FAILED"
    return (
        "DEPENDENCY_BLOCKED"
        if missing_dependency_headers(diagnostic)
        else "COMPILE_FAILED"
    )


def coverage_summary(probes, results, inventory):
    """Completeness is checked against the source inventory, never observed passes."""
    expected_paths = [row["path"] for row in inventory["production"]]
    expected = set(expected_paths)
    actual = [row["path"] for row in results]
    names = [row["name"] for row in probes]
    valid_manifest = (
        bool(expected)
        and len(expected) == len(expected_paths)
        and len(actual) == len(set(actual))
        and set(actual) == expected
        and len(names) == len(PROBE_NAMES)
        and set(names) == PROBE_NAMES
    )
    counts = dict(Counter(row["status"] for row in results))
    all_results = [*probes, *results]
    statuses = {row["status"] for row in all_results}
    if not valid_manifest or statuses - {
        "PASS",
        "COMPILE_FAILED",
        "DEPENDENCY_BLOCKED",
    }:
        status = "ERROR"
    elif "COMPILE_FAILED" in statuses:
        status = "NOT_COMPATIBLE"
    elif "DEPENDENCY_BLOCKED" in statuses:
        status = "INCOMPLETE"
    else:
        status = "COMPILE_COMPATIBLE"
    return {
        "status": status,
        "expected_production_tus": len(expected),
        "reported_production_tus": len(results),
        "translation_unit_counts": counts,
        "manifest_complete": valid_manifest,
        "all_production_tus_attempted": valid_manifest
        and all(
            row["status"] in {"PASS", "COMPILE_FAILED", "DEPENDENCY_BLOCKED", "TIMEOUT"}
            for row in results
        ),
        "all_production_tus_passed": valid_manifest
        and all(row["status"] == "PASS" for row in results),
        "all_public_probes_passed": len(probes) == len(PROBE_NAMES)
        and set(names) == PROBE_NAMES
        and all(row["status"] == "PASS" for row in probes),
        "dependency_blocked_paths": [
            row["path"] for row in results if row["status"] == "DEPENDENCY_BLOCKED"
        ],
        "out_of_scope_count": len(inventory["out_of_scope"]),
    }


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
    library = {
        "InfiniOps": "infiniops",
        "InfiniRT": "infinirt",
        "InfiniCCL": "infiniccl",
    }[package]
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
    for name in ("ccl_prefix", "pybind11_include", "python_include"):
        value = getattr(args, name, None)
        if value is not None:
            inputs[name] = _no_symlink(value)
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
    if "ccl_prefix" in inputs:
        sdk_before["ccl"] = _installed_manifest(
            inputs["ccl_prefix"], "InfiniCCL", ["include/infiniccl/infiniccl.h"]
        )
    header_inputs_before = {}
    for name, header in (
        ("pybind11_include", "pybind11/pybind11.h"),
        ("python_include", "Python.h"),
    ):
        if name not in inputs:
            continue
        if not inputs[name].is_dir() or not (inputs[name] / header).is_file():
            raise ValueError(f"Missing explicit {name} header: {header}")
        files = tree_manifest(inputs[name])
        header_inputs_before[name] = {
            "path": str(inputs[name]),
            "files": files,
            "manifest_sha256": manifest_digest(files),
            "revision_provenance": "caller-supplied installed headers; fingerprinted, not source-lock verified",
        }
    for relative in (
        "json/single_include/nlohmann/json.hpp",
        "spdlog/include/spdlog/spdlog.h",
    ):
        if not (inputs["deps"] / relative).is_file():
            raise ValueError(f"Missing frozen LM dependency header: {relative}")
    lm = inputs["sources"] / "InfiniLM"
    tu_inventory = discover_translation_units(lm)
    original = lm / ORIGINAL_SOURCE
    original_hash = sha256_file(original)
    lock_hashes = {
        name: sha256_file(inputs[name]) for name in ("source_lock", "deps_lock")
    }
    output.mkdir(parents=True)
    report = {
        "format_version": 2,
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
        "additional_header_inputs_before": header_inputs_before,
        "required_operator_classes": summary["lm_operator_classes"],
        "required_configuration_types": summary["configuration_types"],
        "original_lm_source": {"path": ORIGINAL_SOURCE, "sha256": original_hash},
        "translation_unit_inventory": tu_inventory,
        "translation_units": [
            {"path": row["path"], "target": row["target"], "status": "NOT_RUN"}
            for row in tu_inventory["production"]
        ],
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
        includes = [
            inputs["ops_prefix"] / "include",
            inputs["rt_prefix"] / "include",
            lm / "csrc",
            inputs["deps"] / "spdlog/include",
            inputs["deps"] / "json/single_include",
        ]
        if "ccl_prefix" in inputs:
            includes.extend(
                [
                    inputs["ccl_prefix"] / "include",
                    inputs["ccl_prefix"] / "include/infiniccl",
                ]
            )
        includes.extend(inputs[name] for name in header_inputs_before)
        common = [
            str(compiler),
            "-std=c++17",
            "-fsyntax-only",
            "-fmax-errors=0",
            "-D_GLIBCXX_USE_CXX11_ABI=0",
            "-O3",
            "-fPIC",
            *["-I" + str(path) for path in includes],
        ]
        report["compile_recipe"] = {
            "common_argv": common,
            "target_defines": {
                "infinilm_runtime": ["USE_INFINIRT_GRAPH"],
                "_infinilm": [],
            },
            "scope": "fixed xmake source selection and C++17/ABI0/release/PIC target defines; syntax only, no xmake package/link execution",
        }
        candidates = [*summary["lm_operator_classes"], *summary["configuration_types"]]

        def compile_unit(name, unit, unit_scope, defines):
            command = [*common, *["-D" + define for define in defines], str(unit)]
            try:
                evidence = run_command(
                    command, cwd=output, log_prefix=output / name, timeout=args.timeout
                )
            except OSError as error:
                evidence = {
                    "argv": command,
                    "cwd": str(output),
                    "exit_code": None,
                    "timed_out": False,
                    "error": str(error),
                }
            evidence.update(
                name=name,
                unit_scope=unit_scope,
                source=str(unit),
                source_sha256=sha256_file(unit),
            )
            diagnostic = (
                Path(evidence["stderr"]).read_text(encoding="utf-8", errors="replace")
                if "stderr" in evidence
                else ""
            )
            evidence["missing_symbol_diagnostic_hints"] = missing_symbols(
                diagnostic, candidates
            )
            evidence["missing_dependency_headers"] = missing_dependency_headers(
                diagnostic
            )
            evidence["status"] = compilation_outcome(evidence, diagnostic, candidates)
            return evidence

        for name, unit, unit_scope in units:
            report["probes"].append(
                compile_unit(name, unit, unit_scope, ["USE_INFINIRT_GRAPH"])
            )
        for index, row in enumerate(tu_inventory["production"]):
            evidence = compile_unit(
                f"tu-{index:04d}",
                lm / row["path"],
                "unchanged-original-LM-production-source",
                row["defines"],
            )
            evidence.update(
                path=row["path"],
                target=row["target"],
                defines=row["defines"],
                ops_dependency=row["ops_dependency"],
            )
            report["translation_units"][index] = evidence
        report["status"] = coverage_summary(
            report["probes"], report["translation_units"], tu_inventory
        )["status"]
    except (OSError, RuntimeError, ValueError) as error:
        report["error"] = str(error)
    finally:
        report["coverage"] = coverage_summary(
            report["probes"], report["translation_units"], tu_inventory
        )
        try:
            report["source_after"] = check_sources(
                inputs["sources"], inputs["source_lock"]
            )
            report["dependencies_after"] = check_sources(
                inputs["deps"], inputs["deps_lock"], projects=LM_INPUT_PROJECTS
            )
            report["installed_sdks_unchanged"] = all(
                tree_manifest(inputs[name + "_prefix"]) == sdk_before[name]["files"]
                for name in sdk_before
            )
            report["additional_header_inputs_unchanged"] = all(
                tree_manifest(inputs[name]) == row["files"]
                for name, row in header_inputs_before.items()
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
                or not report["additional_header_inputs_unchanged"]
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
        "--source-lock", type=Path, default=VERIFICATION.parent / "profiles/infini_lm/inputs/stack.lock.json"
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
    result.add_argument(
        "--ccl-prefix",
        type=Path,
        help="Optional installed InfiniCCL SDK; missing dependencies remain blockers",
    )
    result.add_argument(
        "--pybind11-include",
        type=Path,
        help="Optional installed include root containing pybind11/pybind11.h; fully fingerprinted",
    )
    result.add_argument(
        "--python-include",
        type=Path,
        help="Optional installed include root containing Python.h; fully fingerprinted",
    )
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
                    "coverage": report["coverage"],
                    "probes": [
                        {
                            key: row[key]
                            for key in (
                                "name",
                                "exit_code",
                                "timed_out",
                                "status",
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
