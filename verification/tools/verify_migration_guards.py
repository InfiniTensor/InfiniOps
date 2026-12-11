#!/usr/bin/env python3
"""Exercise incremental CMake integrity failures in a disposable source copy."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def verify(source, output, rt_prefix, cmake="cmake", compiler=None):
    source, output, rt_prefix = source.resolve(), output.resolve(), rt_prefix.resolve()
    if output.exists() or any(output == p or p in output.parents for p in (source, rt_prefix)):
        raise ValueError("Guard output must be new and outside source/RT inputs")
    output.mkdir(parents=True)
    copied = output / "source"
    shutil.copytree(source, copied, ignore=shutil.ignore_patterns(
        ".git", ".build", ".cache", "__pycache__", ".ruff_cache"))
    build = output / "build"
    evidence = []

    def run(name, command):
        result = subprocess.run([str(v) for v in command], capture_output=True, timeout=180)
        stdout, stderr = output / (name + ".stdout.log"), output / (name + ".stderr.log")
        stdout.write_bytes(result.stdout)
        stderr.write_bytes(result.stderr)
        evidence.append({"name": name, "argv": [str(v) for v in command],
                         "exit_code": result.returncode,
                         "stdout": stdout.name, "stderr": stderr.name,
                         "stdout_sha256": hashlib.sha256(result.stdout).hexdigest(),
                         "stderr_sha256": hashlib.sha256(result.stderr).hexdigest()})
        return result.returncode, (result.stdout + result.stderr).decode("utf-8", errors="replace")

    command = [cmake, "-S", copied, "-B", build, "-G", "Ninja",
               "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_PREFIX_PATH=" + str(rt_prefix),
               "-DPython3_EXECUTABLE=" + Path(sys.executable).as_posix(),
               "-DINFINIOPS_ENABLE_LM_COMPAT=ON", "-DINFINIOPS_ENABLE_NVIDIA=OFF", "-DBUILD_TESTING=OFF"]
    if compiler:
        command += ["-DCMAKE_CXX_COMPILER=" + compiler]
    status, diagnostic = run("baseline-configure", command)
    if status or '"status": "VERIFIED"' not in diagnostic:
        raise RuntimeError("Baseline CMake configure did not verify the original native package")
    guards = []
    native = copied / "providers/lm_native"
    scenarios = [
        ("kernel-change", native / "src/native/cpu/ops/fill/fill.h", "Native input differs"),
        ("public-helper-change", copied / "legacy/frozen/infiniops-1ca4777/src/data_type.h", "Public declaration differs"),
        ("provider-omission", native / "source-manifest.json", "Native provider inventory differs"),
        ("extra-old-dispatch", native / "src/operator.h", "Unexpected or missing imported native source"),
    ]
    for name, path, marker in scenarios:
        original = path.read_bytes() if path.exists() else None
        try:
            if name == "provider-omission":
                manifest = json.loads(original)
                manifest["providers"] = [p for p in manifest["providers"] if p["operator"] != "fill"]
                path.write_text(json.dumps(manifest), encoding="utf-8")
            else:
                path.write_bytes((original or b"") + b"\n// controlled integrity negative control\n")
            code, diagnostic = run(name, [cmake, "--build", build, "--parallel", "1"])
            if code == 0 or marker not in diagnostic:
                raise RuntimeError(f"{name}: expected reconfigure rejection was not observed")
            guards.append({"name": name, "status": "REJECTED_AS_EXPECTED", "marker": marker})
        finally:
            if original is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(original)
        # Restore a clean configured state so the next negative control has
        # no dependence on the previous failure's partial generation.
        code, diagnostic = run(name + "-restore-configure", command)
        if code:
            raise RuntimeError("Restored source no longer configures")
    report = {"status": "PASSED", "scope": "CPU configure/incremental-integrity negative controls",
              "sdk_qualified": False, "source": str(source), "rt_prefix": str(rt_prefix),
              "guards": guards, "commands": evidence}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rt-prefix", type=Path, required=True)
    parser.add_argument("--cmake", default="cmake")
    parser.add_argument("--compiler")
    args = parser.parse_args()
    print(json.dumps(verify(args.source, args.output, args.rt_prefix, args.cmake, args.compiler)))
