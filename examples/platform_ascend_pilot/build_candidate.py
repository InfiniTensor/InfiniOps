"""Build the source-package pilot against one already-built fixed InfiniRT.

This stage compiles and installs only. Device execution is a separate step.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree(root):
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*")) if p.is_file()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    task = root.parent
    out = root / "evidence"
    out.mkdir(exist_ok=False)
    manifest = json.loads((root / "input-manifest.json").read_text())
    for relative, expected in manifest["files"].items():
        if sha(root / relative) != expected:
            raise RuntimeError("source mismatch: " + relative)
    rt = task / "rt-sdk"
    old = task / "old-sdk"
    guards = {"rt": tree(rt), "old": tree(old)}
    cann = "/usr/local/Ascend/ascend-toolkit/8.2.RC1"
    prefix = root / "sdk"
    package = root / "package"
    provider_package = root / "host/legacy/providers/ascend/locked_native"
    if not (provider_package / "provider-package.cmake").is_file():
        provider_package = package
    common = ["-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_COMPILER=/usr/bin/g++",
              "-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=0", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
              "-DInfiniRT_DIR=" + str(rt / "lib/cmake/InfiniRT")]
    rpath = ";".join((str(prefix / "lib"), str(rt / "lib"), cann + "/lib64",
                      "/usr/local/Ascend/driver/lib64/driver"))
    commands = [
        ["cmake", "-S", str(root / "host"), "-B", str(root / "build"), *common,
         "-DCMAKE_INSTALL_PREFIX=" + str(prefix), "-DCMAKE_INSTALL_RPATH=" + rpath,
         "-DINFINIOPS_LIBSTDCXX_ABI=0", "-DINFINIOPS_ENABLE_LM_COMPAT=ON",
         "-DINFINIOPS_ENABLE_NVIDIA=OFF", "-DBUILD_TESTING=OFF",
         "-DINFINIOPS_PACKAGE_PATHS=" + str(provider_package),
         "-DASCEND_PILOT_FIXED_OPS_SOURCE=" + str(task / "fixed/InfiniOps"),
         "-DASCEND_PILOT_CANN=" + cann],
        ["cmake", "--build", str(root / "build"), "-j2"],
        ["cmake", "--install", str(root / "build")],
        ["cmake", "-S", str(package / "consumer"), "-B", str(root / "consumer-build"),
         *common, "-DInfiniOps_DIR=" + str(prefix / "lib/cmake/InfiniOps"),
         "-DASCEND_PILOT_MODERN=ON", "-DCMAKE_BUILD_RPATH=" + rpath],
        ["cmake", "--build", str(root / "consumer-build"), "-j2"],
    ]
    env = os.environ.copy()
    for name in ("CXXFLAGS", "CFLAGS", "LDFLAGS", "CMAKE_PREFIX_PATH", "LD_PRELOAD", "PYTHONPATH"):
        env.pop(name, None)
    env["OMP_NUM_THREADS"] = "1"
    report = {"scope": "build only; no device execution", "commands": [], "status": "RUNNING",
              "input_manifest_sha256": sha(root / "input-manifest.json"), "guards_before": guards}
    try:
        for i, argv in enumerate(commands):
            log = out / f"command-{i:02}.log"
            start = time.monotonic()
            with log.open("wb") as stream:
                result = subprocess.run(argv, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT)
            report["commands"].append({"argv": argv, "exit_code": result.returncode,
                                       "seconds": time.monotonic() - start, "log": log.name,
                                       "sha256": sha(log)})
            print(i, result.returncode, log, flush=True)
            (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            if result.returncode:
                raise RuntimeError(f"build command {i} failed")
        report["status"] = "BUILT_NOT_EXECUTION_TESTED"
    except BaseException as exc:
        report["status"] = "FAILED"
        report["error"] = repr(exc)
        raise
    finally:
        report["guards_after"] = {"rt": tree(rt), "old": tree(old)}
        report["guards_unchanged"] = report["guards_after"] == guards
        report["input_mismatches_after"] = [p for p, h in manifest["files"].items() if sha(root / p) != h]
        report["installed"] = tree(prefix) if prefix.exists() else {}
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        if not report["guards_unchanged"] or report["input_mismatches_after"]:
            raise RuntimeError("input/SDK guard failed")


if __name__ == "__main__":
    main()
