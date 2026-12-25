#!/usr/bin/env python3
"""Fresh, exclusive evidence for the CPU SDK slice. Never overwrites a PASS.

Source/header identity and installed binary identity are reported separately;
this tool does not prove an existing binary's source-to-build provenance.
"""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import traceback

from generate_contracts import read_contract
from runner_codegen import canonical_case_hash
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

    def run(command, extra_bins=(), *, expected_error=None):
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
        if expected_error is not None:
            if result.returncode == 0 or expected_error not in " ".join(output.split()):
                raise RuntimeError(f"expected configuration rejection: {expected_error}; see {log}")
        elif result.returncode:
            raise RuntimeError(f"command failed: {command[0]}; see {log}")
        return output

    provenance = verify_installed(args, work, run)

    def configure(src, build, prefixes, extra=(), *, expected_error=None):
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
                f"-DINFINIOPS_TEST_RT_SOURCE={args.rt_source.resolve().as_posix()}",
                f"-DINFINIOPS_TEST_RT_PREFIX={rt.as_posix()}",
                "-DINFINIOPS_TEST_REQUIRE_RT=ON",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DCMAKE_INSTALL_LIBDIR=lib",
                "-DCMAKE_PREFIX_PATH=" + ";".join(p.as_posix() for p in prefixes),
                *extra,
            ],
            expected_error=expected_error,
        )
        if expected_error is None:
            run([args.cmake, "--build", build, "--parallel", "4"])

    root_files = ("CMakeLists.txt", "LICENSE", "THIRD_PARTY.txt")
    if (source / "package.json").is_file():
        root_files += ("package.json",)
    minimal = ("cmake", "include", "testing", "src", "contracts", "suites", "tools")
    folders = minimal + ("providers", "profiles", "tests", "examples", "legacy")

    def copy_source(dest, subdirs):
        dest.mkdir()
        for name in root_files:
            shutil.copyfile(source / name, dest / name)
        for folder in subdirs:
            shutil.copytree(source / folder, dest / folder,
                            ignore=shutil.ignore_patterns("__pycache__"))

    def fingerprint():
        selected = [source / name for name in root_files]
        for folder in folders:
            selected.extend(
                p for p in (source / folder).rglob("*")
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
        [f"-DCMAKE_INSTALL_PREFIX={sdk.as_posix()}", "-DBUILD_TESTING=ON",
         "-DINFINIOPS_ENABLE_LEGACY=ON"],
    )
    suffix = ".exe" if os.name == "nt" else ""
    output = run([base / ("infiniops_runtime_tests" + suffix)], [base])
    if "PASS shared_cases=4 " not in output:
        raise RuntimeError("base shared suite did not fully execute")
    run([base / ("infiniops_shared_suites" + suffix)], [base])
    run([sys.executable, "-B", source / "tests/test_codegen.py"])
    run([sys.executable, "-B", source / "tests/test_verify_sdk.py"])
    env.update(INFINIOPS_TEST_RT_SOURCE=str(args.rt_source.resolve()),
               INFINIOPS_TEST_RT_PREFIX=str(rt), INFINIOPS_TEST_REQUIRE_RT="1")
    run([sys.executable, "-B", source / "tests/test_test_runner.py"])
    run([args.cmake, "--install", base])
    for notice in ("LICENSE", "THIRD_PARTY.txt"):
        installed = sdk / "share/licenses/InfiniOps" / notice
        if (
            not installed.is_file()
            or installed.read_bytes() != (source / notice).read_bytes()
        ):
            raise RuntimeError(
                f"Missing or changed SDK redistribution notice: {notice}"
            )
    consumer = work / "consumer"
    configure(source / "tests/installed_consumer", consumer, [sdk, rt])
    run([consumer / ("installed_consumer" + suffix)], [sdk / "bin", sdk / "lib"])
    # Reproduce the old ON -> OFF install residue without modifying the
    # deliverable SDK. A leftover marker must not switch the installed ABI.
    mode_sdk = work / "mode-regression-sdk"
    shutil.copytree(sdk, mode_sdk)
    marker = mode_sdk / "include/infini/ops/compat/enabled.h"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("#pragma once\n#define INFINIOPS_ENABLE_LM_COMPAT 1\n", encoding="utf-8")
    mode_consumer = work / "mode-regression-consumer"
    configure(source / "tests/installed_consumer", mode_consumer, [mode_sdk, rt],
              ["-DINFINIOPS_EXPECT_LM_COMPAT_MODE=0"])
    run([mode_consumer / ("installed_consumer" + suffix)], [mode_sdk / "bin", mode_sdk / "lib"])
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
    run([extended / ("infiniops_shared_suites" + suffix)], [extended])

    # Remove an external provider and reconfigure the SAME build. No stale
    # registration/object/default may remain in the resulting host library.
    provider.unlink()
    configure(
        source, extended, [rt], ["-DINFINIOPS_PROVIDER_PATHS=", "-DBUILD_TESTING=ON"]
    )
    removed_output = run([extended / ("infiniops_runtime_tests" + suffix)], [extended])
    if (
        "PASS shared_cases=4 " not in removed_output
        or "external.cpu.add.reverse" in removed_output
    ):
        raise RuntimeError("removed external provider survived reconfiguration")

    # A source package can expose multiple typed views of one implementation.
    # Verify the actual installed global Registry, not a private test registry.
    set_build, set_sdk = work / "provider-set-build", work / "provider-set-sdk"
    configure(
        source,
        set_build,
        [rt],
        [
            "-DINFINIOPS_PROVIDER_PATHS="
            + (source / "tests/fixtures/provider_set/providers").as_posix(),
            f"-DCMAKE_INSTALL_PREFIX={set_sdk.as_posix()}",
            "-DBUILD_TESTING=ON",
        ],
    )
    run([args.cmake, "--install", set_build])
    set_consumer = work / "provider-set-consumer"
    configure(source / "tests/provider_set_consumer", set_consumer, [set_sdk, rt])
    set_output = run(
        [set_consumer / ("provider_set_consumer" + suffix)],
        [set_sdk / "bin", set_sdk / "lib"],
    )
    if "PASS installed provider set descriptors=3 shared_cases=12" not in set_output:
        raise RuntimeError("installed batch registration inventory or suites differ")
    configure(
        source, set_build, [rt], ["-DINFINIOPS_PROVIDER_PATHS=", "-DBUILD_TESTING=ON"]
    )
    set_removed = run(
        [set_build / ("infiniops_runtime_tests" + suffix)], [set_build]
    )
    if "PASS shared_cases=4 " not in set_removed or "fixture.cpu.add.view_" in set_removed:
        raise RuntimeError("removed provider set survived reconfiguration")

    # Genuine three-file new-op integration: edit only a disposable source copy.
    copied = work / "new-operator-source"
    copy_source(copied, folders)

    def tree_fingerprint(root):
        return {
            p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        }

    old_copy = tree_fingerprint(copied)
    fixture = source / "tests/fixtures/new_operator"
    add_suite = source / "suites/arithmetic/add.json"
    combined = suite_expectations(add_suite, fixture / "mul_suite.json")
    additions = {
        "contracts/arithmetic/example_mul.json": "mul.json",
        "providers/cpu/native/ops/arithmetic/example_mul/strided.cc": "mul_primary.cc",
        "suites/arithmetic/example_mul.json": "mul_suite.json",
    }
    for destination, filename in additions.items():
        (copied / destination).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(fixture / filename, copied / destination)
    new_copy = tree_fingerprint(copied)
    if set(new_copy) - set(old_copy) != set(additions) or any(
        new_copy[k] != v for k, v in old_copy.items()
    ):
        raise RuntimeError("new operator required more than its three authoring files")
    new_build = work / "new-operator-build"
    new_sdk = work / "new-operator-sdk"
    configure(
        copied,
        new_build,
        [rt],
        [f"-DCMAKE_INSTALL_PREFIX={new_sdk.as_posix()}", "-DBUILD_TESTING=ON",
         "-DINFINIOPS_PLATFORM_PACKAGES=cpu/native/ops",
         "-DINFINIOPS_FILES_cpu_native=arithmetic/example_mul/strided.cc"],
    )
    new_output = run([new_build / ("infiniops_shared_suites" + suffix), "--device", "cpu"], [new_build])
    if not public_suite_executed(new_output, combined):
        raise RuntimeError(
            "new contract did not execute its public suite and functional API"
        )
    run([new_build / ("infiniops_runtime_tests" + suffix)], [new_build])
    run([args.cmake, "--install", new_build])
    installed_suites = work / "new-installed-suites"
    configure(
        source / "tests/suite_consumer",
        installed_suites,
        [new_sdk, rt],
        [f"-DSUITE_SOURCE={(new_build / 'generated/shared_suites.cc').as_posix()}"],
    )
    installed_output = run(
        [installed_suites / ("installed_public_suite" + suffix)],
        [new_sdk / "bin", new_sdk / "lib"],
    )

    if not standalone_suite_executed(installed_output, combined):
        raise RuntimeError("installed new contract did not execute all cases")

    # The same new contract lives entirely out of tree. A helper TU has no
    # registration anchor; it is still compiled and required at link time.
    external_new = work / "new-contract-package"
    for folder in ("contracts", "providers", "suites"):
        (external_new / folder).mkdir(parents=True)
    shutil.copyfile(fixture / "mul.json", external_new / "contracts/mul.json")
    shutil.copyfile(fixture / "mul_suite.json", external_new / "suites/mul.json")
    text = (fixture / "mul.cc").read_text()
    text, replacements = re.subn(
        r"left\s*\*\s*right", "external_multiply(left, right)", text
    )
    if replacements != 1:
        raise RuntimeError("external multi-TU fixture has changed")
    (external_new / "providers/mul.cc").write_text(
        "float external_multiply(float, float);\n" + text
    )
    (external_new / "providers/helper.cc").write_text(
        "float external_multiply(float a, float b) { return a*b; }\n"
    )
    external_build = work / "new-contract-build"
    configure(
        source,
        external_build,
        [rt],
        [f"-DINFINIOPS_PACKAGE_PATHS={external_new.as_posix()}", "-DBUILD_TESTING=ON"],
    )
    external_output = run(
        [external_build / ("infiniops_shared_suites" + suffix)], [external_build]
    )
    if not public_suite_executed(external_output, combined):
        raise RuntimeError("external new-contract/helper package did not execute")
    run([external_build / ("infiniops_runtime_tests" + suffix)], [external_build])
    for relative in (
        "contracts/mul.json",
        "suites/mul.json",
        "providers/mul.cc",
        "providers/helper.cc",
    ):
        (external_new / relative).unlink()
    configure(
        source,
        external_build,
        [rt],
        [f"-DINFINIOPS_PACKAGE_PATHS={external_new.as_posix()}", "-DBUILD_TESTING=ON"],
    )
    headers = external_build / "generated/include/infini/ops/contracts"
    if (headers / "example_mul.h").exists() or (headers / "example_mul.contract.json").exists():
        raise RuntimeError("deleted external contract left generated public artifacts")
    run([external_build / ("infiniops_shared_suites" + suffix)], [external_build])
    removed_sdk = work / "removed-contract-sdk"
    run([args.cmake, "--install", external_build, "--prefix", removed_sdk])
    if (removed_sdk / "include/infini/ops/contracts/example_mul.h").exists():
        raise RuntimeError("deleted contract was still installed")

    # Exercise physical source pruning. The existing Add contract and suite
    # are executed only by the external implementation and installed consumer.
    pruned = work / "pruned-source"
    copy_source(pruned, minimal)
    (pruned / "providers").mkdir()
    for filename in ("CMakeLists.txt", "ProductRegistry.cc.in"):
        shutil.copyfile(source / "providers" / filename, pruned / "providers" / filename)
    pruned_package = work / "pruned-add-package"
    (pruned_package / "providers").mkdir(parents=True)
    shutil.copyfile(source / "examples/external_provider/add_reverse.cc",
                    pruned_package / "providers/add_reverse.cc")
    (pruned_package / "provider-package.cmake").write_text(
        'infiniops_add_provider_package(NAME pruned_add ROOT "${CMAKE_CURRENT_LIST_DIR}" '
        'REQUIRES_CONTRACTS arithmetic/add)\n',
        encoding="utf-8",
    )
    pruned_build = work / "pruned-build"
    pruned_sdk = work / "pruned-sdk"
    configure(pruned, pruned_build, [rt], [
        "-DBUILD_TESTING=OFF",
        "-DINFINIOPS_ENABLE_BUILTIN_CPU=OFF",
        f"-DINFINIOPS_PACKAGE_PATHS={pruned_package.as_posix()}",
        f"-DCMAKE_INSTALL_PREFIX={pruned_sdk.as_posix()}",
    ])
    run([args.cmake, "--install", pruned_build])
    if (pruned_sdk / "include/infini/ops.h").exists():
        raise RuntimeError("pruned SDK installed the old InfiniOps entry point")
    pruned_consumer = work / "pruned-consumer"
    configure(source / "tests/suite_consumer", pruned_consumer, [pruned_sdk, rt], [
        f"-DSUITE_SOURCE={(pruned_build / 'generated/shared_suites.cc').as_posix()}",
    ])
    pruned_output = run([pruned_consumer / ("installed_public_suite" + suffix)],
                        [pruned_sdk / "bin", pruned_sdk / "lib"])
    pruned_cases = suite_expectations(add_suite)
    if not standalone_suite_executed(pruned_output, pruned_cases):
        raise RuntimeError("pruned SDK did not execute the external Add provider")
    configure(pruned, work / "pruned-missing-infinitensor-profile", [rt], [
        "-DINFINIOPS_ENABLE_INFINITENSOR_CPU_ATEN=ON",
        "-DBUILD_TESTING=OFF",
    ], expected_error="The selected recipe requires the fixed InfiniTensor profile")

    # Exercise the full public catalog using the same physically pruned source.
    # A contract may be installed before any implementation is selected for it.
    declarations = sorted((pruned / "contracts").rglob("*.json"))
    contract_paths = [
        declaration.relative_to(pruned / "contracts").with_suffix("").as_posix()
        for declaration in declarations
    ]
    contract_names = {
        read_contract(declaration)["functional_name"]
        for declaration in declarations
    }
    catalog_prefix = work / "catalog-sdk"
    catalog_build = work / "catalog-build"
    configure(pruned, catalog_build, [rt], [
        "-DINFINIOPS_ENABLE_BUILTIN_CPU=OFF",
        f"-DINFINIOPS_PACKAGE_PATHS={pruned_package.as_posix()}",
        f"-DINFINIOPS_PUBLIC_CONTRACTS={';'.join(contract_paths)}",
        f"-DCMAKE_INSTALL_PREFIX={catalog_prefix.as_posix()}",
    ])
    run([args.cmake, "--install", catalog_build])
    public_headers = catalog_prefix / "include/infini/ops/contracts"
    expected_headers = [f"{name}.h" for name in sorted(contract_names)] + ["all.h"]
    if (
        {header.name for header in public_headers.glob("*.h")} != set(expected_headers)
        or {file.name for file in public_headers.glob("*.contract.json")}
        != {f"{name}.contract.json" for name in contract_names}
        or (catalog_prefix / "include/infini/ops.h").exists()
    ):
        raise RuntimeError("installed modern catalog does not match the public declarations")
    catalog_consumer = work / "catalog-consumer"
    catalog_consumer.mkdir()
    (catalog_consumer / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.18)\n"
        "project(InstalledPublicCatalog LANGUAGES CXX)\n"
        "find_package(InfiniOps CONFIG REQUIRED)\n"
        "add_executable(installed_public_catalog main.cc)\n"
        "set_target_properties(installed_public_catalog PROPERTIES "
        "CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)\n"
        "target_link_libraries(installed_public_catalog PRIVATE InfiniOps::infiniops)\n",
        encoding="utf-8",
    )
    (catalog_consumer / "main.cc").write_text(
        "".join(f"#include <infini/ops/contracts/{name}>\n" for name in expected_headers)
        + "int main() {}\n",
        encoding="utf-8",
    )
    configure(catalog_consumer, work / "catalog-consumer-build", [catalog_prefix, rt])

    # Public fixtures expand to plain data in the SDK. The product-only
    # build is also checked with the entire suites/ tree physically absent.
    installed_data = catalog_prefix / "share/InfiniOps/suites"
    for name in contract_names:
        data = json.loads((installed_data / (name + ".json")).read_text(encoding="utf-8"))
        if not data.get("cases") or "generator" in data:
            raise RuntimeError(f"incomplete installed fixture: {name}")
    product = work / "product-only-source"
    copy_source(product, [folder for folder in minimal if folder != "suites"])
    shutil.copytree(pruned / "providers", product / "providers")
    product_build, product_sdk = work / "product-only-build", work / "product-only-sdk"
    configure(product, product_build, [rt], [
        "-DBUILD_TESTING=OFF", "-DINFINIOPS_ENABLE_SUITES=OFF",
        "-DINFINIOPS_ENABLE_BUILTIN_CPU=OFF",
        f"-DINFINIOPS_PACKAGE_PATHS={pruned_package.as_posix()}",
        f"-DCMAKE_INSTALL_PREFIX={product_sdk.as_posix()}",
    ])
    run([args.cmake, "--install", product_build])
    if ((product_sdk / "share/InfiniOps/suites").exists() or
            not (product_sdk / "include/infini/ops/contracts/add.h").is_file()):
        raise RuntimeError("product-only SDK did not isolate suites from contracts")

    # A green CPU run must not stand in for a selected NVIDIA or external suite.
    installed_suite_source = source / "tests/sdk/installed_shared_suites"
    configure(
        installed_suite_source, work / "disabled-device-suites", [catalog_prefix, rt],
        ["-DINFINIOPS_INSTALLED_SUITES=add;softmax"],
        expected_error="Suite softmax requires INFINIOPS_INSTALLED_SUITE_NVIDIA=ON",
    )
    configure(
        installed_suite_source, work / "external-driver-suites", [catalog_prefix, rt],
        ["-DINFINIOPS_INSTALLED_SUITES=add;fill_from_tensor"],
        expected_error="Suite fill_from_tensor requires the separate execution driver cambricon.tensor",
    )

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
        "scope": "CPU Add legacy slice, source package extension and full installed modern C++ catalog",
        "rt_provenance": provenance,
        "infini_rt_prefix": str(rt),
        "compiler": args.compiler,
        "base_shared_cases": 4,
        "extended_shared_cases": 8,
        "external_package_files": ["add_reverse.cc"],
        "new_operator_authoring_files": sorted(additions),
        "new_operator_core_edits": 0,
        "external_new_contract_multi_tu": True,
        "installed_provider_set_views": 2,
        "installed_provider_set_shared_cases": 12,
        "removed_provider_set_reconfigure": True,
        "removed_provider_and_contract_reconfigure": True,
        "pruned_modern_sdk_external_provider_cases": len(standalone_cases(pruned_cases)),
        "pruned_sdk_rejects_missing_selected_infinitensor_profile": True,
        "pruned_modern_catalog_contracts": len(declarations),
        "pruned_modern_catalog_headers": len(expected_headers),
        "installed_suite_selection_rejects_unexecuted_cases": True,
        "installed_mode_ignores_stale_compat_marker": True,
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
                "scope": "CPU SDK integration",
                "error": str(error),
                "failure_log": str(log),
                "commands": evidence,
            },
        )
        raise
    publish_new(args.report, result)
    print(f"PASS reproducible SDK integration: {args.report}")


def suite_expectations(*suites):
    """Use the authored cases as an independent oracle for installed runners."""
    expected = {}
    for path in suites:
        suite = json.loads(path.read_text(encoding="utf-8"))
        for group in ("cases", "shared_cases", "session_cases"):
            for case in suite.get(group, []):
                key = f"{suite['contract']}/{case['name']}"
                if key in expected:
                    raise ValueError(f"duplicate suite case: {key}")
                status = "expected_rejection" if case.get("expect_reject") else "pass"
                expected[key] = (group, canonical_case_hash(suite["contract"], case), status)
    return expected


def standalone_cases(expected):
    return [key for key, (group, _, _) in expected.items() if group == "cases"]


def standalone_suite_executed(output, expected):
    """The installed standalone C++ oracle runs only the primary cases."""
    primary = standalone_cases(expected)
    contracts = len({key.split("/", 1)[0] for key in primary})
    return contracts > 0 and output.strip() == f"PASS public_suites={contracts} cases={len(primary)}"


def public_suite_executed(output, expected):
    """Development execution coverage only; SDK load identity is checked separately."""
    cases = len(expected)
    contracts = len({name.split("/", 1)[0] for name in expected})
    records = []
    for line in output.splitlines():
        if line.startswith('{'):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                return False
    if "INCOMPLETE" in output or "FAIL" in output or not cases or not contracts:
        return False
    if not all(isinstance(r, dict) for r in records):
        return False
    manifests = [r for r in records if r.get('record') == 'run_manifest']
    summaries = [r for r in records if r.get("record") == "run_summary"]
    if len(manifests) != 1 or len(summaries) != 1:
        return False
    manifest, summary = manifests[0], summaries[0]
    if (manifest.get("selected_contracts") != contracts or manifest.get("selected_cases") != cases
            or summary.get("selected_cases") != cases or summary.get("unsupported_cases") != 0
            or summary.get("status") != "development_pass" or records[-1] != summary):
        return False
    # Session cases are optional in the general runner manifest. These CPU
    # fixtures have full support, so also require a default result for each.
    required = {key: digest for key, (group, digest, _) in expected.items()
                if group != "session_cases"}
    selected = manifest.get("required_selected")
    if not isinstance(selected, list) or len(selected) != len(required):
        return False
    for row in selected:
        if not isinstance(row, dict) or not isinstance(row.get("case"), str):
            return False
        if row["case"] not in required or required.pop(row["case"]) != row.get("case_hash"):
            return False
    passed = rejected = 0
    defaults = set()
    for row in records:
        if "record" in row:
            continue
        key = row.get("case")
        if not isinstance(key, str) or key not in expected:
            return False
        _, digest, status = expected[key]
        if row.get("case_hash") != digest or row.get("status") != status:
            return False
        if row.get("entry") == "functional_default":
            if key in defaults:
                return False
            defaults.add(key)
        elif row.get("entry") != "provider":
            return False
        if status == "pass":
            passed += 1
        else:
            rejected += 1
    return (defaults == expected.keys() and passed == summary.get("executed_invocations")
            and rejected == summary.get("expected_rejections"))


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
