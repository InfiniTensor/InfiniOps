"""Installed SDK round-trip. All builds and edits stay in a disposable directory."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from generate_contracts import read_contract


def run(*argv, expect=None):
    result = subprocess.run(argv, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if (expect is None and result.returncode) or (expect is not None and (
            not result.returncode or expect not in " ".join(result.stdout.split()))):
        raise RuntimeError(f"{argv}: {result.stdout}")
    return result.stdout


def main(rt, work):
    work.mkdir()
    pkg, sdk, consumer = work / "package", work / "sdk", work / "client"
    for part in ("contracts/arithmetic", "suites/arithmetic", "providers", "include/acme"):
        (pkg / part).mkdir(parents=True)
    fixture = ROOT / "tests/fixtures/new_operator"
    shutil.copyfile(fixture / "mul.json", pkg / "contracts/arithmetic/example_mul.json")
    shutil.copyfile(fixture / "mul_suite.json", pkg / "suites/arithmetic/example_mul.json")
    shutil.copyfile(fixture / "mul.cc", pkg / "providers/mul.cc")
    # Existing flat contract packages still work alongside canonical family paths.
    declaration = read_contract(ROOT / "contracts/creation/fill.json")
    declaration["rule"]["header"] = "acme/rule.h"
    (pkg / "contracts/fill.json").write_text(json.dumps(declaration), encoding="utf-8")
    shutil.copyfile(ROOT / "suites/creation/fill.json", pkg / "suites/fill.json")
    shutil.copyfile(ROOT / "include/infini/ops/rules/fill_v1.h", pkg / "include/acme/detail.h")
    (pkg / "include/acme/rule.h").write_text("#include <acme/detail.h>\n")
    (pkg / "include/acme/private.h").touch()
    entry = pkg / "provider-package.cmake"
    package = ('infiniops_add_provider_package(NAME acme ROOT "${CMAKE_CURRENT_LIST_DIR}" '
               'LANGUAGES CXX REQUIRES_CONTRACTS arithmetic/example_mul')
    entry.write_text(package + ')\n')
    build = work / "ops-build"
    config = ["cmake", "-S", ROOT, "-B", build, "-G", "Ninja", "-DBUILD_TESTING=OFF",
              f"-DCMAKE_PREFIX_PATH={rt}", "-DCMAKE_BUILD_TYPE=Release",
              f"-DINFINIOPS_PACKAGE_PATHS={pkg}", "-DCMAKE_INSTALL_LIBDIR=lib"]
    run(*config, expect="missing rule acme/rule.h")
    (pkg / "runtime.bin").write_bytes(b"provider payload")
    entry.write_text(package + ' PUBLIC_HEADERS acme/rule.h acme/detail.h)\n'
                     'install(FILES "${CMAKE_CURRENT_LIST_DIR}/runtime.bin" DESTINATION lib)\n')
    duplicate = work / "duplicate/contracts/arithmetic"
    duplicate.mkdir(parents=True)
    shutil.copyfile(fixture / "mul.json", duplicate / "example_mul.json")
    run(*config, f"-DINFINIOPS_PACKAGE_PATHS={pkg};{work}/duplicate", expect="Public contract path already owned")
    run(*config)
    run("cmake", "--build", build, "-j3")
    run("cmake", "--install", build, "--prefix", sdk)
    index = json.loads((sdk / "share/InfiniOps/contract-index.json").read_text())
    assert {record["path"] for record in index["contracts"]} == {"arithmetic/add", "arithmetic/example_mul", "fill"}
    assert not (sdk / "include/acme/private.h").exists()
    for record in index["contracts"]:
        header = sdk / "include" / record["header"]
        assert record["sha256"] in header.read_text()
    # A package may register runtime installs during discovery. The SDK
    # preflight must reject a mismatched prefix before executing any of them.
    conflict = work / "conflict"
    old_index = conflict / "share/InfiniOps/contract-index.json"
    old_index.parent.mkdir(parents=True)
    old_index.write_text("{}")
    (old_index.parent / "sdk-headers.sha256").write_bytes(
        (sdk / "share/InfiniOps/sdk-headers.sha256").read_bytes())
    payload = Path("lib/runtime.bin")
    assert (sdk / payload).read_bytes() == b"provider payload"
    run("cmake", "--install", build, "--prefix", conflict, expect="fresh prefix")
    assert not (conflict / payload).exists(), "provider runtime installed before preflight"
    # Directory installs must not silently pick up new files after the link.
    extra = build / "generated/include/extra.h"
    extra.write_text("// added after the build\n")
    run("cmake", "--install", build, "--prefix", conflict, expect="Rebuild InfiniOps")
    assert not (conflict / payload).exists()
    extra.unlink()
    # Contract IDs and package paths are stable across this header edit.
    rule = pkg / "include/acme/detail.h"
    saved = rule.read_bytes()
    rule.write_bytes(saved + b"\n// edited header\n")
    run(*config)
    run("cmake", "--install", build, "--prefix", conflict, expect="Rebuild InfiniOps")
    assert not (conflict / payload).exists()
    rule.write_bytes(saved)
    # Changing only the package source must also invalidate the build receipt.
    impl = pkg / "providers/mul.cc"
    original = impl.read_bytes()
    impl.write_bytes(original + b"\n// edited\n")
    run(*config)
    run("cmake", "--install", build, "--prefix", conflict, expect="Rebuild InfiniOps")
    assert not (conflict / payload).exists()
    impl.write_bytes(original)
    lock = sdk / "share/InfiniOps/providers.sha256"
    assert "package/acme/providers/mul.cc" in lock.read_text()
    run(*config, f"-DINFINIOPS_EXPECTED_PROVIDER_LOCK={lock}")
    (pkg / "providers/unexpected.cc").touch()
    run(*config, expect="Provider source lock mismatch")
    pkg.rename(work / "no-longer-at-build-path")

    # A second package must be able to require, compile and run the installed contract.
    (consumer / "alt/providers").mkdir(parents=True)
    (consumer / "alt/providers/alternate.cc").write_text(
        '#include <infini/ops/contracts/fill.h>\n' +
        (fixture / "mul.cc").read_text().replace("example_cpu_mul", "alternative_mul")
        .replace("example.cpu.mul", "acme.alternative"))
    (consumer / "CMakeLists.txt").write_text("""cmake_minimum_required(VERSION 3.18)
project(LocalSuite LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS ProviderSDK)
include("${InfiniOps_TESTING_MODULE}")
infiniops_add_test_runner(local RUNNERS cpu
  CONTRACTS "${InfiniOps_CONTRACT_DIR}/example_mul.contract.json"
  SUITES "${InfiniOps_SUITE_DIR}/example_mul.json")
infiniops_attach_provider(TARGET local ROOT alt REQUIRES_CONTRACTS arithmetic/example_mul fill)
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.19)
  infiniops_attach_provider(TARGET local SOURCE other.cc REQUIRES_CONTRACTS arithmetic/add)
endif()
""")
    shutil.copyfile(ROOT / "examples/external_provider/add_reverse.cc", consumer / "other.cc")
    client = work / "client-build"
    run("cmake", "-S", consumer, "-B", client, "-G", "Ninja", f"-DCMAKE_PREFIX_PATH={sdk};{rt}")
    run("cmake", "--build", client, "-j3")
    exe = client / ("local.exe" if os.name == "nt" else "local")
    for opts, kinds in (([], {"provider", "local_default"}), (["--provider", "acme.alternative"], {"provider"})):
        output = run(exe, *opts)
        rows = [json.loads(line) for line in output.splitlines() if '"status":"pass"' in line]
        assert len(rows) == 2 * len(kinds) and {row["entry"] for row in rows} == kinds
        assert {row["provider"] for row in rows} == {"acme.alternative"}
    run(exe, "--provider", "example.cpu.mul", expect="provider_missing")

    def fingerprint():
        return {p.relative_to(sdk): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sdk.rglob("*") if p.is_file()}

    before = fingerprint()
    run(*config, "-DINFINIOPS_PACKAGE_PATHS=", "-DINFINIOPS_EXPECTED_PROVIDER_LOCK=")
    fresh = work / "fresh"
    run("cmake", "--install", build, "--prefix", fresh, expect="Rebuild InfiniOps")
    assert not fresh.exists()
    run("cmake", "--build", build, "-j3")
    run("cmake", "--install", build, "--prefix", sdk, expect="fresh prefix")
    assert before == fingerprint()
    run("cmake", "--install", build, "--prefix", fresh)
    assert (fresh / "share/InfiniOps/providers.sha256").read_bytes() != lock.read_bytes()
    # An older, indexed prefix may still contain declarations omitted by the
    # current profile. Reject it before touching any installed file.
    previous = work / "previous"
    shutil.copytree(fresh, previous)
    (previous / "share/InfiniOps/sdk-headers.sha256").unlink()
    (previous / "include/infini/ops/graph_capture.h").write_text("// previous hooks")
    marker = previous / "share/InfiniOps/providers.sha256"
    marker.write_bytes(b"previous lock")
    run("cmake", "--install", build, "--prefix", previous, expect="no header inventory")
    assert marker.read_bytes() == b"previous lock"
    # InfiniTensor hooks add headers and symbols without changing contract IDs.
    if (ROOT / "legacy/infini_tensor/CMakeLists.txt").exists():
        hooks = work / "hooks"
        hook_config = [*config, "-DINFINIOPS_PACKAGE_PATHS=",
                       "-DINFINIOPS_ENABLE_INFINITENSOR_ATEN_HOOKS=ON"]
        run(*hook_config, "-DINFINIOPS_ENABLE_LEGACY=OFF",
            expect="InfiniTensor compatibility requires INFINIOPS_ENABLE_LEGACY")
        run(*hook_config, "-DINFINIOPS_ENABLE_LEGACY=ON")
        run("cmake", "--install", build, "--prefix", hooks, expect="Rebuild InfiniOps")
        assert not hooks.exists()
        run("cmake", "--build", build, "-j3")
        run("cmake", "--install", build, "--prefix", fresh, expect="fresh prefix")
        run("cmake", "--install", build, "--prefix", hooks)
        test = work / "hook-client"
        test.mkdir()
        (test / "CMakeLists.txt").write_text("""cmake_minimum_required(VERSION 3.18)
project(HookClient LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
add_executable(check main.cc)
target_link_libraries(check PRIVATE InfiniOps::infiniops)
""")
        (test / "main.cc").write_text("""#include <infini/ops/graph_capture.h>
int main() {
  return infini::ops::BeginGraphCaptureMemory(infini::rt::Device(infini::rt::Device::Type::kCpu, 0), nullptr) ? 1 : 0;
}
""")
        run("cmake", "-S", test, "-B", test / "build", "-G", "Ninja", f"-DCMAKE_PREFIX_PATH={hooks};{rt}")
        run("cmake", "--build", test / "build")
        run("cmake", "-E", "env", f"LD_LIBRARY_PATH={hooks}/lib:{rt}/lib",
            test / "build" / ("check.exe" if os.name == "nt" else "check"))
    print("PASS package exports, rule dependencies, local defaults, explicit isolation and safe reinstall")


if __name__ == "__main__":
    main(*(Path(arg).resolve() for arg in sys.argv[1:]))
