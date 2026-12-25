"""End-to-end authoring budget. Run against a disposable source copy and a real RT."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import sys

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/source_package"


def run(*args, fail=False):
    proc = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if bool(proc.returncode) != fail:
        raise RuntimeError(f"{args} exited {proc.returncode}\n{proc.stdout[-4000:]}")
    return proc.stdout


def tree(root):
    return {p.relative_to(root): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts}


def check_runner_selection(work, source, rt):
    # Configure only. No accelerator SDK or device is needed to inspect CTest.
    module = work / "runner.cmake"
    module.write_text("add_library(mock_toolkit INTERFACE)\n"
                      "infiniops_add_cuda_style_test_runner(ID iluvatar DEVICE iluvatar RUNTIME_TARGET mock_toolkit)\n")
    native = "cpu/native/cat"
    if not (source / "providers" / native / "provider-package.cmake").exists():
        return  # Cropped source distributions need not include the standalone package.
    package = work / "device-package"
    package.mkdir()
    (package / "provider-package.cmake").write_text(
        'infiniops_add_provider_package(NAME mock_device ROOT "${CMAKE_CURRENT_LIST_DIR}" '
        'REQUIRES_CONTRACTS movement/cat SOURCES mock.cc LANGUAGES CXX)\n'
        'set_property(TARGET infiniops_package_mock_device PROPERTY INFINIOPS_REQUIRED_TEST_SUITES '
        'iluvatar=movement/cat)\n')
    (package / "mock.cc").write_text(
        '#include <infini/ops/provider_sdk.h>\n'
        'struct mock_device final { static void publish(infini::ops::sdk::Registry &) {} };\n'
        'INFINIOPS_IMPLEMENTATION(GROUP, mock_device)\n')
    for name, platform in (("mixed", native), ("device", "")):
        build = work / name
        run("cmake", "-S", source, "-B", build, f"-DCMAKE_PREFIX_PATH={rt}", "-DBUILD_TESTING=ON",
            "-DINFINIOPS_ENABLE_BUILTIN_CPU=OFF", f"-DINFINIOPS_TEST_RUNNER_PACKAGES={module}",
            f"-DINFINIOPS_PACKAGE_PATHS={package}", f"-DINFINIOPS_PLATFORM_PACKAGES={platform}")
        ctest = (build / "CTestTestfile.cmake").read_text(encoding="utf-8")
        assert "public_shared_suites_iluvatar" in ctest
        assert ('"--device" "cpu"' in ctest) == (name == "mixed")


def check(work, rt, tuning, crypto):
    source, build, sdk = (work / name for name in ("source", "build", "sdk"))
    # Leave unrelated worktrees, local builds and downloaded SDKs outside the fixture.
    source.mkdir()
    for name in ("CMakeLists.txt", "LICENSE", "THIRD_PARTY.txt", "package.json"):
        if (ROOT / name).is_file():
            shutil.copyfile(ROOT / name, source / name)
    for name in ("cmake", "contracts", "examples", "include", "legacy", "profiles", "providers",
                 "src", "suites", "testing", "tests", "tools", "tuning"):
        if (ROOT / name).is_dir():
            shutil.copytree(ROOT / name, source / name,
                            ignore=shutil.ignore_patterns("__pycache__", ".build", "build", ".git"))
    check_runner_selection(work, source, rt)
    options = [f"-DCMAKE_PREFIX_PATH={rt}", "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=ON"]
    if tuning:
        options += ["-DINFINIOPS_ENABLE_TUNING=ON", "-DINFINIOPS_TUNING_DEPLOYMENT=admission"]
        if crypto:
            options.append(f"-DINFINIOPS_TUNING_CRYPTO_LIBRARY={crypto.resolve()}")
    run("cmake", "-S", source, "-B", build, *options, "-DINFINIOPS_PLATFORM_PACKAGES=cpu/native/ops")
    generated = build / "generated"
    runner = build / ("infiniops_shared_suites" + (".exe" if os.name == "nt" else ""))

    def rebuild():
        run("cmake", "--build", build, "--target", "infiniops_shared_suites")
        return {name: (generated / name).read_bytes() for name in (
            "providers.sha256", "provider_assembly.cc", "contract-index.json")}

    def invoke(provider, case, *, fail=False):
        out = run(runner, "--device", "cpu", "--provider", provider,
                  "--case", "example.square@1:Tensor.out/" + case, fail=fail)
        if fail:
            assert "domain_rejected" in out, out
            return
        passes = [json.loads(s) for s in out.splitlines() if s.startswith('{"status":"pass"')]
        assert len(passes) == 1 and passes[0]["provider"] == provider, out

    frozen = work / "frozen"
    run("cmake", "-S", source, "-B", frozen, *options)
    initial = rebuild()
    frozen_files = {name: (frozen / "generated" / name).read_bytes() for name in initial}
    baseline = tree(source)
    ops = Path("ops/arithmetic/square")
    added = {}
    for rel in (Path("contracts/arithmetic/square.json"), Path("suites/arithmetic/square.json"),
                ops / "impl_0001.cc", ops / "impl_0002.cc"):
        dest = Path("providers/cpu/native") / rel if rel.parent == ops else rel
        (source / dest).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(EXAMPLE / rel, source / dest)
        added[dest] = hashlib.sha256((EXAMPLE / rel).read_bytes()).hexdigest()
        if len(added) == 3:
            first = rebuild()
            assert tree(source) == {**baseline, **added}
            invoke("cpu_native.cpu.arithmetic.square.impl_0001", "guard")
            rejected = run(runner, "--device", "cpu", "--provider", "cpu_native.cpu.arithmetic.square.impl_0001",
                           "--case", "example.square@1:Tensor.out/reject_alias", fail=True)
            assert "expected_rejection" in rejected and "zero_execution" in rejected, rejected
            assert "DEVELOPMENT_PASS" in run(runner, "--device", "cpu")
    second = rebuild()
    assert tree(source) == {**baseline, **added}
    assert first["contract-index.json"] == second["contract-index.json"]
    assert first["providers.sha256"] != second["providers.sha256"]
    inventory = [json.loads(row) for row in run(runner, "--device", "cpu", "--list-providers").splitlines()]
    square, = [r for r in inventory if r["contract"] == "example.square@1:Tensor.out"]
    assert square["providers"] == ["cpu_native.cpu.arithmetic.square.impl_0001",
                                   "cpu_native.cpu.arithmetic.square.impl_0002"], square
    invoke("cpu_native.cpu.arithmetic.square.impl_0002", "signed")
    invoke("cpu_native.cpu.arithmetic.square.impl_0001", "fp64")
    invoke("cpu_native.cpu.arithmetic.square.impl_0002", "fp64", fail=True)
    invoke("cpu_native.cpu.arithmetic.square.impl_0002", "guard", fail=True)
    assert "DEVELOPMENT_PASS" in run(runner, "--device", "cpu")

    # An unexercised variant must fail even while the primary passes every case.
    variant = source / dest
    original = variant.read_bytes()
    variant.write_bytes(original.replace(b"return args.input.IsContiguous()", b"return false && args.input.IsContiguous()"))
    rebuild()
    missed = run(runner, "--device", "cpu", fail=True)
    assert "required_provider_not_executed" in missed and "cpu_native.cpu.arithmetic.square.impl_0002" in missed, missed
    variant.write_bytes(original)
    assert rebuild() == second

    # Leaving files in the tree must not affect products that did not opt in.
    run("cmake", "-S", source, "-B", frozen, *options)
    for name, data in frozen_files.items():
        assert (frozen / "generated" / name).read_bytes() == data, name
    run("cmake", "--build", frozen, "--target", "infiniops")
    run("cmake", "--install", build, "--prefix", sdk)
    client = work / "client"
    client.mkdir()
    (client / "CMakeLists.txt").write_text(
        'cmake_minimum_required(VERSION 3.18)\nproject(Check LANGUAGES CXX)\n'
        'find_package(InfiniOps REQUIRED CONFIG)\nadd_executable(probe probe.cc)\n'
        'target_link_libraries(probe PRIVATE InfiniOps::infiniops)\n'
        'infiniops_attach_provider(TARGET probe ROOT "${PACKAGE}")\n'
        'if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.19)\n'
        '  set(INFINIOPS_FILES_cpu_native spatial/avg_pool2d/impl_0001.cc spatial/max_pool2d/impl_0001.cc)\n'
        '  infiniops_attach_provider(TARGET probe ROOT "${NATIVE}/ops/spatial/avg_pool2d/impl_0001.cc")\n'
        '  infiniops_attach_provider(TARGET probe ROOT "${NATIVE}/ops")\n'
        '  file(TOUCH "${CMAKE_BINARY_DIR}/overlap")\n'
        'endif()\n'
        'include("${InfiniOps_TESTING_MODULE}")\n'
        'infiniops_add_test_runner(installed_cases RUNNERS cpu '
        'CONTRACTS "${InfiniOps_CONTRACT_DIR}/square.contract.json" '
        'SUITES "${InfiniOps_SUITE_DIR}/square.json")\n'
        'infiniops_attach_provider(TARGET installed_cases ROOT "${PACKAGE}")\n'
        'set(INFINIOPS_FILES_example_native arithmetic/square/impl_0002.cc)\n'
        'add_executable(other probe.cc)\n'
        'target_compile_definitions(other PRIVATE VARIANT_ONLY=1)\n'
        'target_link_libraries(other PRIVATE InfiniOps::infiniops)\n'
        'infiniops_attach_provider(TARGET other ROOT "${PACKAGE}")\n')
    shutil.copyfile(ROOT / "tests/sdk/probes/source_admission.cc", client / "probe.cc")
    # A second project selects a subset before its sibling needs a new
    # source. The imported target is visible only where the package is loaded.
    siblings = work / "siblings"
    private = siblings / "private"
    shutil.copytree(EXAMPLE, private)
    # Renumbering creates a new ID. Reverse file order to verify that it
    # cannot silently promote a variant to primary.
    (private / ops / "impl_0001.cc").rename(private / ops / "impl_0007.cc")
    entry = private / "provider-package.cmake"
    entry.write_text("add_library(Vendor::Runtime INTERFACE IMPORTED)\n" +
                     entry.read_text().replace("LANGUAGES CXX", "LANGUAGES CXX LINK_LIBRARIES Vendor::Runtime"))
    (siblings / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.18)\nproject(Siblings LANGUAGES CXX)\n"
        "find_package(InfiniOps CONFIG REQUIRED)\nadd_subdirectory(narrow)\nadd_subdirectory(all_ops)\n")
    for name in ("narrow", "all_ops"):
        part = siblings / name
        part.mkdir()
        (part / "CMakeLists.txt").write_text(
            f'add_executable({name} "${{PROBE}}")\n'
            + ("set(INFINIOPS_FILES_example_native arithmetic/square/impl_0002.cc)\n"
               "target_compile_definitions(narrow PRIVATE VARIANT_ONLY=1)\n" if name == "narrow" else "")
            + 'target_compile_definitions(' + name + ' PRIVATE RENUMBERED=1)\n'
            + f"target_link_libraries({name} PRIVATE InfiniOps::infiniops)\n"
            + f'infiniops_attach_provider(TARGET {name} ROOT "${{PACKAGE}}")\n')
    split = work / "split"
    run("cmake", "-S", siblings, "-B", split, f"-DCMAKE_PREFIX_PATH={sdk};{rt}",
        f"-DPACKAGE={private}", f"-DPROBE={client / 'probe.cc'}")
    run("cmake", "--build", split)
    for name in ("narrow", "all_ops"):
        run(split / name / (name + (".exe" if os.name == "nt" else "")))

    out = work / "consumer"
    run("cmake", "-S", client, "-B", out, f"-DCMAKE_PREFIX_PATH={sdk};{rt}",
        f"-DPACKAGE={EXAMPLE}", f"-DNATIVE={source / 'providers/cpu/native'}")
    if (out / "overlap").exists():
        assembly = (out / "probe-provider-assembly.cc").read_text()
        for name in ("avg_pool2d", "max_pool2d"):
            identity = f"cpu_native/spatial/{name}/impl_0001.cc/cpu"
            suffix = hashlib.sha256(identity.encode()).hexdigest()[:16]
            assert assembly.count(f"register_leaf_cpu_native_{suffix}(registry,") == 1, assembly
    run("cmake", "--build", out)
    probe = out / ("probe.exe" if os.name == "nt" else "probe")
    run(probe)
    if tuning:
        driver = [sys.executable, "-B", sdk / "share/InfiniOps/tools/tuning/deploy.py"]
        cache = work / "deployment"
        command = ["--dir", cache, "--", probe, "decision"]
        assert json.loads(run(*driver, "run", *command))["elapsed_ns"] == 2
        assert "installed 1" in run(*driver, "tune", *command)
        assert json.loads(run(*driver, "run", *command))["elapsed_ns"] == 1
        run(*driver, "clear", "--dir", cache)
        assert json.loads(run(*driver, "run", *command))["elapsed_ns"] == 2
    installed = run(out / ("installed_cases.exe" if os.name == "nt" else "installed_cases"),
                    "--device", "cpu")
    def records(log):
        return sorted((r["case"], r["case_hash"], r["status"])
                      for r in (json.loads(line) for line in log.splitlines() if line.startswith('{'))
                      if r.get("case", "").startswith("example.square@"))
    checks = records(installed)
    assert checks and checks == records(run(runner, "--device", "cpu")), installed
    assert "expected_rejection" in installed and "local_default" in installed, installed

    run(out / ("other.exe" if os.name == "nt" else "other"))

    external = work / "package"
    shutil.copytree(EXAMPLE, external)
    for directory in ("contracts", "suites"):
        (external / directory / "unused.json").write_text("invalid unselected input")
    cropped = work / "cropped"
    run("cmake", "-S", ROOT, "-B", cropped, *options, f"-DINFINIOPS_PACKAGE_PATHS={external}",
        "-DINFINIOPS_FILES_example_native=arithmetic/square/impl_0002.cc")
    run("cmake", "--build", cropped, "--target", "infiniops_shared_suites")
    only = run(cropped / runner.name, "--device", "cpu", "--case", "example.square@1:Tensor.out/signed")
    assert "executed_invocations=1" in only and "example_native.cpu.arithmetic.square.impl_0002" in only, only

    (source / dest).unlink()
    assert rebuild() == first
    for path in added:
        if path != dest:
            (source / path).unlink()
    assert rebuild() == initial
    assert tree(source) == baseline
    assert not (generated / "include/infini/ops/contracts/square.h").exists()
    assert not (generated / "suites/square.json").exists()
    print("PASS files=3+1 default=unchanged explicit=checked isolated=1 installed=1 removed=1")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Admission tests require Python assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("rt", type=Path)
    parser.add_argument("--tuning", action="store_true")
    parser.add_argument("--crypto", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        rt, crypto, cwd = args.rt.resolve(), args.crypto and args.crypto.resolve(), Path.cwd()
        try:
            os.chdir(tmp)  # Avoid loading the outer CTest SDK through a relative library path.
            check(Path(tmp), rt, args.tuning, crypto)
        finally:
            os.chdir(cwd)
