"""Build the fixed RT and fixed old Add/Copy/RMS reference in an isolated task.

No operator is run by this stage. Invoke under nice -n 10. Builds use -j2.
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    out = root / "stage1"
    out.mkdir(exist_ok=False)
    manifest = json.loads((root / "input-manifest.json").read_text())
    for rel, expected in manifest["files"].items():
        if sha(root / rel) != expected:
            raise RuntimeError(f"input mismatch: {rel}")
    cann = "/usr/local/Ascend/ascend-toolkit/8.2.RC1"
    rt = root / "rt-sdk"
    old = root / "old-sdk"
    selection = out / "selected-ops.json"
    selection.write_text(json.dumps({op: {"implementations": [0]} for op in ("add", "copy", "rms_norm")}, indent=2)+"\n")
    common = ["-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_COMPILER=/usr/bin/g++", "-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=0", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", "-DAUTO_DETECT_DEVICES=OFF", "-DWITH_CPU=ON", "-DWITH_ASCEND=ON", "-DWITH_NVIDIA=OFF", "-DASCEND_HOME="+cann]
    commands = [
        ["cmake", "-S", str(root/"fixed/InfiniRT"), "-B", str(out/"rt-build"), *common, "-DCMAKE_INSTALL_PREFIX="+str(rt), "-DINFINI_RT_BUILD_TESTING=OFF", "-DINFINI_RT_BUILD_DOCS=OFF"],
        ["cmake", "--build", str(out/"rt-build"), "-j2"],
        ["cmake", "--install", str(out/"rt-build")],
        ["cmake", "-S", str(root/"fixed/InfiniOps"), "-B", str(out/"old-build"), *common, "-DCMAKE_INSTALL_PREFIX="+str(old), "-DINFINI_RT_ROOT="+str(rt), "-DBUILD_ASCEND_CUSTOM=OFF", "-DWITH_TORCH=OFF", "-DWITH_LINKED=OFF", "-DGENERATE_PYTHON_BINDINGS=OFF", "-DINFINI_OPS_BUILD_DOCS=OFF", "-DINFINI_OPS_OPS="+str(selection), "-DCMAKE_INSTALL_RPATH="+str(rt/"lib")+";"+cann+"/lib64;/usr/local/Ascend/driver/lib64/driver"],
        ["cmake", "--build", str(out/"old-build"), "-j2"],
        ["cmake", "--install", str(out/"old-build")],
    ]
    env = os.environ.copy()
    for key in ("CXXFLAGS", "CFLAGS", "LDFLAGS", "CMAKE_PREFIX_PATH", "LD_PRELOAD", "PYTHONPATH"):
        env.pop(key, None)
    env["OMP_NUM_THREADS"] = "1"
    report = {"scope": "CPU compilation only; fixed Ascend RT plus old native reference; no execution", "input_manifest_sha256": sha(root/"input-manifest.json"), "commands": [], "status": "RUNNING"}
    try:
        for i, argv in enumerate(commands):
            log = out/f"command-{i:02}.log"
            start = time.monotonic()
            with log.open("wb") as stream:
                result = subprocess.run(argv, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT)
            report["commands"].append({"argv":argv,"exit_code":result.returncode,"elapsed_seconds":time.monotonic()-start,"log":log.name,"sha256":sha(log)})
            (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
            print(i, result.returncode, log, flush=True)
            if result.returncode:
                raise RuntimeError(f"command {i} failed; original log retained")
        report["status"]="BUILT_NOT_EXECUTION_TESTED"
    except BaseException as exc:
        report["status"]="FAILED"
        report["error"]=repr(exc)
        raise
    finally:
        report["input_mismatches_after"]=[rel for rel, expected in manifest["files"].items() if sha(root/rel)!=expected]
        report["installed_files"]={str(prefix.relative_to(root)):{p.relative_to(prefix).as_posix():sha(p) for p in sorted(prefix.rglob('*')) if p.is_file()} for prefix in (rt,old) if prefix.exists()}
        (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
