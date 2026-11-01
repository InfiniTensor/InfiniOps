"""Offline Linux builder for the pinned legacy RT -> Ops -> CCL SDK.

API: plan_build(config) validates inputs without writing; build_sdk(config,
dry_run=True) returns the plan, or executes it when dry_run=False. Config has
schema_version=1, source_root, source_lock, artifact_root, artifact_manifest,
output_root, jobs, and toolchain={cmake, python, cc, cxx, nvcc, ninja, patch,
cuda_root}. Every path is absolute. output_root must not exist.

Artifact manifest: {schema_version:1, components:{NAME:{path:RELATIVE_DIRECTORY,
files:{RELATIVE_FILE:SHA256}, manifest_sha256:SHA256}}}. Required components are
cutlass, flash_attention, flash_attention_cutlass, marlin, nlohmann_json, sampling, tvm_ffi,
nccl. Each is a complete, separately staged tree of regular files, no links.
sampling/tvm_ffi roots are site-packages layouts including original dist-info.
nccl contains include/nccl.h and lib/libnccl.so (resolved regular library).
Manifest provenance/approval is external; the report pins its actual file hash.

Legacy CMake writes generated files into its source directory. Consequently
builds use byte-verified disposable copies under output_root/work-sources.
The locked input sources and external artifact trees are checked before/after.
No network acquisition or package installation is performed by this module.
"""

from __future__ import annotations

from email.parser import Parser
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import time

from .io import read_json
from .sources import (
    _no_symlink,
    _safe_relative,
    check_sources,
    manifest_digest,
    read_lock,
    sha256_file,
    tree_manifest,
    write_json_new,
)


COMPONENTS = {
    "cutlass",
    "flash_attention",
    "flash_attention_cutlass",
    "marlin",
    "sampling",
    "tvm_ffi",
    "nccl",
    "nlohmann_json",
}
SOURCE_PROJECTS = ("InfiniRT", "InfiniOps", "InfiniCCL")
TOOLS = {"cmake", "python", "cc", "cxx", "nvcc", "ninja", "patch", "cuda_root"}
PROFILE = "scripts/configs/infiniops_ops_nvidia_dense_sampling_torch_free.json"
LIBRARY_PATHS = {
    "sampling": "flashinfer_jit_cache/jit_cache/sampling/sampling.so",
    "tvm_ffi": "tvm_ffi/lib/libtvm_ffi.so",
}
LIBRARY_SHA256 = {
    "sampling": "4aa059811da929fac4a4b25b26153649965d9d84ce35f29f06119fa874846c77",
    "tvm_ffi": "7657c74066e959a038324d618d92647a23c79433b3f7a9fbf4fd6354c4d3f9be",
}
EXPECTED_INSTALL = (
    "lib/libinfinirt.so",
    "lib/libinfiniops.so",
    "lib/libinfiniccl.so",
    "lib/sampling.so",
    "lib/libtvm_ffi.so",
    "lib/libnccl.so",
    "lib/libnccl.so.2",
    "include/infini/rt.h",
    "include/infini/ops.h",
    "include/infiniccl/comm.h",
    "lib/cmake/InfiniRT/InfiniRTConfig.cmake",
    "lib/cmake/InfiniOps/InfiniOpsConfig.cmake",
    "lib/cmake/InfiniCCL/InfiniCCLConfig.cmake",
)


class BuildError(ValueError):
    """Build inputs or observed build result do not satisfy the fixed recipe."""


def _exact(value, keys, label):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise BuildError(f"{label}: expected exactly {sorted(keys)}")


def _absolute(value, label):
    if (
        not isinstance(value, str)
        or not value
        or any(x in value for x in ("\0", "\n", "\r", ";"))
    ):
        raise BuildError(f"{label}: invalid absolute path")
    path = Path(value)
    if not path.is_absolute():
        raise BuildError(f"{label}: absolute path required")
    return _no_symlink(path)


def _overlap(left, right):
    left, right = left.resolve(), right.resolve()
    return left == right or left in right.parents or right in left.parents


def _hash_format(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def verify_artifacts(artifact_root, manifest_path):
    """Verify full tree bytes, pinned binary hashes, and package metadata offline."""
    root, manifest_path = _no_symlink(artifact_root), _no_symlink(manifest_path)
    manifest = read_json(manifest_path)
    _exact(manifest, {"schema_version", "components"}, "artifact manifest")
    if type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1:
        raise BuildError("artifact manifest schema_version must be 1")
    _exact(manifest["components"], COMPONENTS, "artifact components")
    records, paths = {}, {}
    for name, entry in manifest["components"].items():
        _exact(entry, {"path", "files", "manifest_sha256"}, f"artifact {name}")
        relative = _safe_relative(entry["path"])
        path = _no_symlink(root.joinpath(*relative.parts))
        if not path.is_relative_to(root):
            raise BuildError(f"Artifact escaped root: {name}")
        files = entry["files"]
        if not isinstance(files, dict) or not files:
            raise BuildError(f"Missing file inventory: {name}")
        for relative_file, digest in files.items():
            _safe_relative(relative_file)
            if not _hash_format(digest):
                raise BuildError(f"Invalid file digest: {name}/{relative_file}")
        if (
            not _hash_format(entry["manifest_sha256"])
            or manifest_digest(files) != entry["manifest_sha256"]
        ):
            raise BuildError(f"Manifest digest mismatch: {name}")
        if tree_manifest(path) != files:
            raise BuildError(f"Artifact tree differs from manifest: {name}")
        if any(_overlap(path, previous) for previous in paths.values()):
            raise BuildError("Artifact component roots must be separate")
        records[name], paths[name] = entry, path
    for name, relative in LIBRARY_PATHS.items():
        if records[name]["files"].get(relative) != LIBRARY_SHA256[name]:
            raise BuildError(f"Pinned binary hash mismatch: {name}/{relative}")
        package = "flashinfer-jit-cache" if name == "sampling" else "apache-tvm-ffi"
        version = "0.6.7+cu128" if name == "sampling" else "0.1.10"
        metadata = list(paths[name].glob("*.dist-info/METADATA"))
        if len(metadata) != 1:
            raise BuildError(
                f"{name}: exactly one complete distribution metadata directory required"
            )
        fields = Parser().parsestr(metadata[0].read_text(encoding="utf-8"))
        if (
            fields.get("Name", "").lower().replace("_", "-") != package
            or fields.get("Version") != version
        ):
            raise BuildError(f"{name}: pinned distribution metadata mismatch")
        if not (metadata[0].parent / "RECORD").is_file():
            raise BuildError(f"{name}: distribution RECORD missing")
    nccl_files = records["nccl"]["files"]
    if not {"include/nccl.h", "lib/libnccl.so"} <= nccl_files.keys():
        raise BuildError("NCCL requires include/nccl.h and resolved lib/libnccl.so")
    header = (paths["nccl"] / "include/nccl.h").read_text(encoding="utf-8")
    major = re.search(r"^\s*#\s*define\s+NCCL_MAJOR\s+(\d+)\s*$", header, re.M)
    if major is None or major.group(1) != "2":
        raise BuildError(
            "NCCL major 2 is required for the fixed libnccl.so.2 install name"
        )
    return {
        "status": "verified",
        "manifest_sha256": sha256_file(manifest_path),
        "components": {
            name: {
                "path": str(paths[name]),
                "manifest_sha256": records[name]["manifest_sha256"],
            }
            for name in sorted(paths)
        },
    }


def _validate(config):
    _exact(
        config,
        {
            "schema_version",
            "source_root",
            "source_lock",
            "artifact_root",
            "artifact_manifest",
            "output_root",
            "jobs",
            "toolchain",
        },
        "build config",
    )
    if type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise BuildError("build schema_version must be 1")
    if type(config["jobs"]) is not int or not 1 <= config["jobs"] <= 256:
        raise BuildError("jobs must be an integer in 1..256")
    paths = {
        key: _absolute(config[key], key)
        for key in (
            "source_root",
            "source_lock",
            "artifact_root",
            "artifact_manifest",
            "output_root",
        )
    }
    if paths["output_root"].exists():
        raise BuildError("output_root must be fresh and must not already exist")
    for key in ("source_root", "artifact_root", "source_lock", "artifact_manifest"):
        if _overlap(paths["output_root"], paths[key]):
            raise BuildError(f"output_root must not overlap {key}")
    _exact(config["toolchain"], TOOLS, "toolchain")
    # System tool paths may be symlinks (e.g. /usr/bin/gcc or /usr/local/cuda).
    # Resolve them at execution; unlike inputs they are not copied or overwritten.
    for name, value in config["toolchain"].items():
        if (
            not isinstance(value, str)
            or not Path(value).is_absolute()
            or any(c in value for c in ("\0", "\n", "\r", ";"))
        ):
            raise BuildError(f"toolchain.{name}: absolute path required")
    source_check = check_sources(paths["source_root"], paths["source_lock"])
    if source_check["status"] != "verified":
        raise BuildError(f"Source integrity mismatch: {source_check['changes']}")
    source_lock = read_lock(paths["source_lock"])
    for name in SOURCE_PROJECTS:
        if "CMakeLists.txt" not in source_lock["projects"][name]["files"]:
            raise BuildError(f"Missing CMake entry: {name}")
    if PROFILE not in source_lock["projects"]["InfiniOps"]["files"]:
        raise BuildError("Pinned full NVIDIA inference profile is missing")
    artifacts = verify_artifacts(paths["artifact_root"], paths["artifact_manifest"])
    return paths, source_check, source_lock, artifacts


def _commands(config, output):
    tools = config["toolchain"]
    prefix, work = output / "sdk", output / "work-sources"
    dependencies = output / "dependencies"
    common = [
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_INSTALL_PREFIX={prefix}",
        "-DCMAKE_INSTALL_LIBDIR=lib",
        "-DWITH_CPU=ON",
        "-DWITH_NVIDIA=ON",
        "-DAUTO_DETECT_DEVICES=OFF",
        "-DAUTO_DETECT_BACKENDS=OFF",
        "-DCMAKE_CUDA_ARCHITECTURES=80",
        "-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=0",
        "-DCMAKE_CUDA_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=0",
        f"-DCMAKE_C_COMPILER={tools['cc']}",
        f"-DCMAKE_CXX_COMPILER={tools['cxx']}",
        f"-DCMAKE_CUDA_COMPILER={tools['nvcc']}",
        f"-DCMAKE_CUDA_HOST_COMPILER={tools['cxx']}",
        f"-DCUDAToolkit_ROOT={tools['cuda_root']}",
        f"-DCMAKE_MAKE_PROGRAM={tools['ninja']}",
        f"-DPython_EXECUTABLE={tools['python']}",
        f"-DPython3_EXECUTABLE={tools['python']}",
        "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
        "-DFETCHCONTENT_UPDATES_DISCONNECTED=ON",
        "-DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF",
        "-DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF",
        f"-DCMAKE_PREFIX_PATH={prefix}",
    ]
    extra = {
        "InfiniRT": [
            "-DINFINI_RT_BUILD_TESTING=OFF",
            "-DINFINI_RT_BUILD_PERFORMANCE_TESTING=OFF",
            "-DINFINI_RT_BUILD_DOCS=OFF",
        ],
        "InfiniOps": [
            f"-DINFINI_RT_ROOT={prefix}",
            "-DWITH_TORCH=OFF",
            "-DWITH_LINKED=ON",
            "-DGENERATE_OPERATOR_CALL_INSTANTIATIONS=ON",
            "-DGENERATE_PYTHON_BINDINGS=OFF",
            "-DBUILD_NVIDIA_FLASH_INFERENCE=ON",
            "-DBUILD_NVIDIA_W4_MARLIN=ON",
            "-DINFINI_OPS_BUILD_DOCS=OFF",
            f"-DINFINI_OPS_OPS={work / 'InfiniOps' / PROFILE}",
            f"-DFETCHCONTENT_SOURCE_DIR_CUTLASS={dependencies / 'cutlass'}",
            f"-DFETCHCONTENT_SOURCE_DIR_FLASH_ATTENTION={dependencies / 'flash_attention'}",
            f"-DFETCHCONTENT_SOURCE_DIR_FLASH_ATTENTION_CUTLASS={dependencies / 'flash_attention_cutlass'}",
            f"-DFETCHCONTENT_SOURCE_DIR_VLLM_MARLIN={dependencies / 'marlin'}",
            f"-DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON={dependencies / 'nlohmann_json'}",
            "-DCMAKE_DISABLE_FIND_PACKAGE_nlohmann_json=ON",
        ],
        "InfiniCCL": [
            "-DWITH_NCCL=ON",
            "-DWITH_OMPI=OFF",
            "-DWITH_MPICH=OFF",
            "-DBUILD_EXAMPLES=OFF",
            # A whole SDK include root contains flat RT/Ops headers such as
            # data_type.h and runtime.h that shadow CCL's own private headers.
            f"-DNCCL_INC={dependencies / 'nccl/include'}",
            f"-DNCCL_LIB={prefix / 'lib/libnccl.so'}",
        ],
    }
    commands = []
    for name in SOURCE_PROJECTS:
        build = output / "build" / name
        for phase, argv in (
            (
                "configure",
                [
                    tools["cmake"],
                    "-S",
                    str(work / name),
                    "-B",
                    str(build),
                    *common,
                    *extra[name],
                ],
            ),
            (
                "build",
                [
                    tools["cmake"],
                    "--build",
                    str(build),
                    "--parallel",
                    str(config["jobs"]),
                ],
            ),
            (
                "install",
                [tools["cmake"], "--install", str(build), "--config", "Release"],
            ),
        ):
            commands.append({"id": f"{name}-{phase}", "argv": argv})
    return commands


def plan_build(config):
    """Validate all local input bytes and return an executable, write-free plan."""
    paths, sources, lock, artifacts = _validate(config)
    output = paths["output_root"]
    return {
        "schema_version": 1,
        "kind": "legacy-sdk-build",
        "status": "PLANNED",
        "sdk_built": False,
        "sdk_qualified": False,
        "scope": "sdk-build-only",
        "source_before": sources,
        "source_lock_sha256": sha256_file(paths["source_lock"]),
        "source_manifests": {
            name: record["source_manifest_sha256"]
            for name, record in lock["projects"].items()
        },
        "artifacts_before": artifacts,
        "output_root": str(output),
        "prefix": str(output / "sdk"),
        "toolchain": config["toolchain"],
        "recipe": {
            "abi": 0,
            "cuda_architectures": [80],
            "build_type": "Release",
            "cuda_version": "12.9",
            "gcc_version": "13.3",
            "cmake_version": "3.31.6",
            "profile": PROFILE,
            "network_acquisition": False,
            "legacy_source_copy": True,
        },
        "commands": _commands(config, output),
    }


def _environment(config, output):
    tools = config["toolchain"]
    prefix = output / "sdk"
    path_dirs = list(
        dict.fromkeys(
            str(Path(tools[name]).parent) for name in sorted(TOOLS - {"cuda_root"})
        )
    )
    path_dirs.extend([str(Path(tools["cuda_root"]) / "bin"), "/usr/bin", "/bin"])
    return {
        "PATH": ":".join(path_dirs),
        "HOME": str(output / "home"),
        "TMPDIR": str(output / "tmp"),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONPATH": str(prefix / "python"),
        "INFINI_ROOT": str(prefix),
        "INFINI_RT_ROOT": str(prefix),
        "CUDA_HOME": tools["cuda_root"],
        "CUDACXX": tools["nvcc"],
        "CC": tools["cc"],
        "CXX": tools["cxx"],
        "LD_LIBRARY_PATH": f"{prefix / 'lib'}:{Path(tools['cuda_root']) / 'lib64'}",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "PIP_NO_INDEX": "1",
    }


def _run(argv, *, cwd, env, log_path, timeout):
    started = time.monotonic()
    with Path(log_path).open("x", encoding="utf-8") as log:
        log.write(
            json.dumps({"argv": argv, "cwd": str(cwd)}, ensure_ascii=False) + "\n"
        )
        log.flush()
        with subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as process:
            try:
                code = process.wait(timeout=timeout)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                raise
    return {"returncode": code, "seconds": time.monotonic() - started}


def _stage(config, plan):
    output = Path(plan["output_root"])
    source_root = Path(config["source_root"])
    lock = read_lock(config["source_lock"])
    for name in SOURCE_PROJECTS:
        target = output / "work-sources" / name
        shutil.copytree(source_root / name, target)
        if tree_manifest(target) != lock["projects"][name]["files"]:
            raise BuildError(f"Staged source copy mismatch: {name}")
    for name in ("cutlass", "flash_attention", "flash_attention_cutlass", "marlin", "nlohmann_json"):
        record = plan["artifacts_before"]["components"][name]
        target = output / "dependencies" / name
        shutil.copytree(record["path"], target)
        if manifest_digest(tree_manifest(target)) != record["manifest_sha256"]:
            raise BuildError(f"Staged artifact mismatch: {name}")
    prefix = output / "sdk"
    (prefix / "python").mkdir(parents=True)
    (prefix / "lib").mkdir()
    (prefix / "include").mkdir()
    for name in ("sampling", "tvm_ffi"):
        root = Path(plan["artifacts_before"]["components"][name]["path"])
        for item in root.iterdir():
            target = prefix / "python" / item.name
            if target.exists():
                raise BuildError(f"Overlapping Python package content: {item.name}")
            if item.is_dir():
                shutil.copytree(item, target)
            else:
                shutil.copy2(item, target)
        installed_library = prefix / "python" / LIBRARY_PATHS[name]
        if sha256_file(installed_library) != LIBRARY_SHA256[name]:
            raise BuildError(f"Staged Python library mismatch: {name}")
        shutil.copy2(installed_library, prefix / "lib" / Path(LIBRARY_PATHS[name]).name)
    nccl = Path(plan["artifacts_before"]["components"]["nccl"]["path"])
    shutil.copy2(nccl / "include/nccl.h", prefix / "include/nccl.h")
    isolated_nccl = output / "dependencies/nccl/include"
    isolated_nccl.mkdir(parents=True)
    shutil.copy2(nccl / "include/nccl.h", isolated_nccl / "nccl.h")
    for filename in ("libnccl.so", "libnccl.so.2"):
        shutil.copy2(nccl / "lib/libnccl.so", prefix / "lib" / filename)


def build_sdk(config, *, dry_run=True, runner=None):
    """Build without touching inputs; failures retain logs and never claim success.

    runner is an injectable subprocess boundary for unit tests. Production callers
    should omit it. Successful build is not LM/collective/model/performance proof.
    """
    try:
        report = plan_build(config)
    except (ValueError, OSError, TypeError) as error:
        return {
            "schema_version": 1,
            "status": "INVALID",
            "sdk_built": False,
            "sdk_qualified": False,
            "scope": "sdk-build-only",
            "errors": [str(error)],
        }
    if dry_run:
        return report
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        report.update(status="INVALID", errors=["Execution requires Linux x86-64"])
        return report
    output = Path(report["output_root"])
    try:
        output.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        report.update(status="INVALID", errors=[str(error)])
        return report
    run = runner or _run
    report["results"], report["errors"] = [], []
    report["status"] = "RUNNING"
    env = _environment(config, output)
    report["environment"] = env
    try:
        for directory in ("logs", "home", "tmp"):
            (output / directory).mkdir()
        write_json_new(output / "plan.json", report)
        _stage(config, report)
        tools = config["toolchain"]
        probes = [
            ("cmake", [tools["cmake"], "--version"], r"cmake version 3\.31\.6(?:\s|$)"),
            (
                "cc",
                [tools["cc"], "-dumpfullversion", "-dumpversion"],
                r"(?m)^13\.3(?:\.\d+)?\s*$",
            ),
            (
                "cxx",
                [tools["cxx"], "-dumpfullversion", "-dumpversion"],
                r"(?m)^13\.3(?:\.\d+)?\s*$",
            ),
            ("nvcc", [tools["nvcc"], "--version"], r"release 12\.9(?:,|\s)"),
            ("python", [tools["python"], "--version"], r"Python 3\.12\.\d+"),
            ("ninja", [tools["ninja"], "--version"], r"(?m)^\d+\.\d+"),
            ("patch", [tools["patch"], "--version"], r"(?m)^GNU patch \d+\.\d+"),
        ]
        for name, argv, expected in probes:
            log = output / "logs" / f"probe-{name}.log"
            result = run(argv, cwd=output, env=env, log_path=log, timeout=30)
            report["results"].append(
                {"id": f"probe-{name}", "argv": argv, "log": str(log), **result}
            )
            if result.get("returncode") != 0 or not re.search(
                expected, log.read_text(encoding="utf-8", errors="replace")
            ):
                raise BuildError(f"Toolchain probe failed: {name}")
        for command in report["commands"]:
            log = output / "logs" / (command["id"] + ".log")
            result = run(
                command["argv"], cwd=output, env=env, log_path=log, timeout=7200
            )
            report["results"].append({**command, "log": str(log), **result})
            if result.get("returncode") != 0:
                raise BuildError(f"Command failed: {command['id']}")
        installed = {}
        prefix = output / "sdk"
        for relative in EXPECTED_INSTALL:
            path = prefix / relative
            resolved = path.resolve(strict=True)
            if (
                not resolved.is_relative_to(prefix.resolve())
                or not resolved.is_file()
                or resolved.stat().st_size == 0
            ):
                raise BuildError(f"Missing or external installed artifact: {relative}")
            installed[relative] = sha256_file(resolved)
        report["installed_files"] = installed
    except (Exception, KeyboardInterrupt) as error:
        report["errors"].append(f"{type(error).__name__}: {error}")
    finally:
        try:
            if sha256_file(config["source_lock"]) != report["source_lock_sha256"]:
                raise BuildError("Source lock changed during build")
            report["source_after"] = check_sources(
                config["source_root"], config["source_lock"]
            )
            if report["source_after"]["status"] != "verified":
                raise BuildError("Locked source trees changed during build")
            report["artifacts_after"] = verify_artifacts(
                config["artifact_root"], config["artifact_manifest"]
            )
            if report["artifacts_after"] != report["artifacts_before"]:
                raise BuildError(
                    "Artifact manifest or component bytes changed during build"
                )
        except (Exception, KeyboardInterrupt) as error:
            report["errors"].append(
                f"Post-build integrity: {type(error).__name__}: {error}"
            )
        report["sdk_built"] = not report["errors"] and "installed_files" in report
        report["status"] = "BUILT" if report["sdk_built"] else "FAILED"
        write_json_new(output / "report.json", report)
    return report
