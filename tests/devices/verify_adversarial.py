"""Compile source providers against the installed SDK and fault the shared suite."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys




DRIVER = r"""#include <infini/ops/testing/add_suite.h>
#include <iostream>
namespace infini::ops::sdk { void register_assembled_providers(Registry&); }
int main() {
  try {
    using namespace infini::ops;
    sdk::Registry registry;
    sdk::register_assembled_providers(registry);
    registry.set_default<contracts::Add>("external.cpu.add.reverse");
    registry.freeze();
    auto ids = registry.provider_ids<contracts::Add>();
    testing::require(ids.size() == 2, "both providers must be exercised");
    for (const auto& id : ids) {
      std::cout << "BEGIN provider=" << id << std::endl;
      testing::run_add_suite(registry, id);
    }
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
"""


def faulty_provider(source, mode):
    source = source.replace(
        '"external.cpu.add.reverse"', '"verification.bad.add"'
    ).replace(
        "INFINIOPS_REGISTER_PROVIDER(external_cpu_add_reverse,",
        "INFINIOPS_REGISTER_PROVIDER(verification_bad_add,",
    )
    statement = "y[yi] = a[ai] + static_cast<float>(attrs.alpha) * b[bi];"
    if source.count(statement) != 1:
        raise ValueError("Example implementation changed; review the fault injection")
    replacements = {
        "control": statement,
        "wrong_result": "y[yi] = 0;",
        "nan": "y[yi] = std::numeric_limits<float>::quiet_NaN();",
        "input_mutation": statement
        + " if (remaining == 1) const_cast<float*>(a)[0] += 1;",
    }
    if mode not in replacements:
        raise ValueError("Unknown fault mode")
    return "#include <limits>\n" + source.replace(statement, replacements[mode])


def check_probe_result(record, mode):
    if record["returncode"] != (0 if mode == "control" else 1):
        raise RuntimeError("Probe did not exit through the expected shared-suite path")
    if "provider=external.cpu.add.reverse shared_cases=4" not in record["stdout"]:
        raise RuntimeError("The normal provider did not run its full shared suite")
    if "BEGIN provider=verification.bad.add" not in record["stdout"]:
        raise RuntimeError("The nondefault provider was not exercised")
    if mode == "control":
        if "provider=verification.bad.add shared_cases=4" not in record["stdout"]:
            raise RuntimeError("The control did not run both full suites")
    else:
        expected = "mutated an input" if mode == "input_mutation" else "golden mismatch"
        if expected not in record["stderr"]:
            raise RuntimeError(
                "Failure did not come from the intended shared-suite check"
            )


def verify(args):
    work, report = args.work.resolve(), args.report.resolve()
    sdk, rt = args.sdk_prefix.resolve(), args.rt_prefix.resolve()
    if report.exists() or work.exists():
        raise ValueError("Work and report must be new")
    if work in report.parents or report in work.parents or work == report:
        raise ValueError("Work and report must not overlap")
    if any(
        p == base or base in p.parents for p in (work, report) for base in (sdk, rt)
    ):
        raise ValueError("Evidence must not modify installed SDKs")
    root = Path(__file__).resolve().parents[2]
    example = (root / "examples/external_provider/add_reverse.cc").read_text()
    assembler = sdk / "share/InfiniOps/tools/assemble_providers.py"
    if not assembler.is_file():
        raise ValueError("Installed provider assembler is missing")
    work.mkdir(parents=True)
    result = {
        "scope": "CPU Add shared-suite fault injection only",
        "sdk_qualified": False,
        "status": "FAIL",
        "cases": [],
        "example_sha256": hashlib.sha256(example.encode()).hexdigest(),
    }
    environment = os.environ.copy()
    environment.pop("LD_PRELOAD", None)
    environment["LD_LIBRARY_PATH"] = os.pathsep.join(str(p / "lib") for p in (sdk, rt))
    environment["PATH"] = os.pathsep.join(
        [str(sdk / "bin"), str(rt / "bin"), environment.get("PATH", "")]
    )
    commands = []

    def run(argv, expected=0):
        process = subprocess.run(
            [str(x) for x in argv],
            cwd=work,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
        )
        record = {
            "argv": [str(x) for x in argv],
            "returncode": process.returncode,
            "stdout": process.stdout,
            "stderr": process.stderr,
        }
        commands.append(record)
        if process.returncode != expected:
            raise RuntimeError(f"Unexpected exit {process.returncode}: {argv[0]}")
        return record

    try:
        for mode in ("control", "wrong_result", "nan", "input_mutation"):
            case = work / mode
            case.mkdir()
            (case / "good.cc").write_text(example)
            (case / "fault.cc").write_text(faulty_provider(example, mode))
            (case / "main.cc").write_text(DRIVER)
            (case / "CMakeLists.txt").write_text("""cmake_minimum_required(VERSION 3.18)
project(SharedSuiteFaultProbe LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
add_executable(probe main.cc good.cc fault.cc assembly.cc)
target_link_libraries(probe PRIVATE InfiniOps::ProviderSDK)
""")
            run(
                [
                    sys.executable,
                    "-B",
                    assembler,
                    "--output",
                    case / "assembly.cc",
                    case / "good.cc",
                    case / "fault.cc",
                ]
            )
            run(
                [
                    args.cmake,
                    "-S",
                    case,
                    "-B",
                    case / "build",
                    "-G",
                    "Ninja",
                    f"-DCMAKE_MAKE_PROGRAM={args.ninja}",
                    f"-DCMAKE_CXX_COMPILER={args.compiler}",
                    "-DCMAKE_PREFIX_PATH=" + ";".join(p.as_posix() for p in (sdk, rt)),
                ]
            )
            run([args.cmake, "--build", case / "build", "--parallel", "2"])
            record = run(
                [case / "build" / ("probe.exe" if os.name == "nt" else "probe")],
                0 if mode == "control" else 1,
            )
            check_probe_result(record, mode)
            result["cases"].append(
                {
                    "mode": mode,
                    "status": "PASS",
                    "probe_returncode": record["returncode"],
                }
            )
        result["status"] = "PASS"
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        result["error"] = str(error)
    result["commands"] = commands
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True)
        stream.write("\n")
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("sdk-prefix", "rt-prefix", "work", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("cmake", "ninja", "compiler"):
        parser.add_argument("--" + name, required=True)
    raise SystemExit(verify(parser.parse_args()))
