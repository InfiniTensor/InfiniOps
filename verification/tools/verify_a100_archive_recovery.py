#!/usr/bin/env python3
"""Package a frozen A100 candidate and verify offline restoration of both releases."""

import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conformance.sources import _no_symlink, _safe_relative, manifest_digest, sha256_file, tree_manifest
from tools.benchmark_lm import extract_wheel


LOAD_CODE = """
import json
from pathlib import Path
import _infinilm, infinilm

maps = {line.split(None, 5)[5].strip()
        for line in Path('/proc/self/maps').read_text().splitlines()
        if len(line.split(None, 5)) == 6}
print('RESTORED=' + json.dumps({
    'package': infinilm.__file__, 'extension': _infinilm.__file__,
    'maps': sorted(p for p in maps if p.startswith('/')),
}))
"""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_hash(path, expected):
    require(sha256_file(path) == expected, f"SHA-256 mismatch: {path}")


def write_json(path, value):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    staged.replace(path)


def verify_build_inputs(directory, build, files, lock_dir=None):
    # The LM build records only the headers, libraries and Ops licenses it consumes.
    recorded_sdk = build["sdk_after"]
    used_files = {
        name: digest for name, digest in files.items()
        if name.startswith(("include/", "lib/", "share/licenses/InfiniOps/"))
    }
    require(build["sdk_before"] == recorded_sdk
            and recorded_sdk["files"] == used_files
            and recorded_sdk["manifest_sha256"] == manifest_digest(used_files),
            "Archived SDK differs from the LM build inputs")
    result = {}
    for key in ("source", "dependencies"):
        label = key + "_lock"
        lock = Path(build["config"][label]) if lock_dir is None else lock_dir / (key + ".lock.json")
        expected = build["inputs_after"][label + "_sha256"]
        check_hash(lock, expected)
        shutil.copyfile(lock, directory / (key + ".lock.json"))
        result[key] = expected
    return result


def verify_python_dependencies(environment, site=None):
    path = Path(environment["site"]) if site is None else site
    require(tree_manifest(path) == environment["files"]
            and manifest_digest(environment["files"]) == environment["manifest_sha256"],
            "Frozen Python dependencies changed")
    return {**environment, "site": str(path)}


def select_external_libraries(runtime_lock, nccl, cuda_runtime_dir=None, cuda_driver_file=None):
    cuda_dirs, external = set(), {}
    for name, digest in runtime_lock["files"].items():
        original = Path(name)
        library = original
        if original.name == nccl.name:
            library = nccl
        elif original.name.startswith(("libcublas", "libcudart")):
            if cuda_runtime_dir is not None:
                library = cuda_runtime_dir / original.name
            cuda_dirs.add(str(library.parent))
        elif original.name.startswith("libcuda.so.") and cuda_driver_file is not None:
            library = cuda_driver_file
        resolved = library.resolve(strict=True)
        check_hash(library if library == original else resolved, digest)
        external[resolved] = digest
    return external, sorted(cuda_dirs)


def make_archive(sdk, files, archive):
    with archive.open("xb") as raw, gzip.GzipFile(
        filename="", mode="wb", fileobj=raw, compresslevel=1, mtime=0
    ) as compressed, tarfile.open(fileobj=compressed, mode="w|", format=tarfile.PAX_FORMAT) as tar:
        for name in sorted(files):
            path = _no_symlink(sdk / _safe_relative(name))
            info = tar.gettarinfo(str(path), arcname="sdk/" + name)
            require(info.isfile(), f"Unexpected SDK entry: {path}")
            info.uid = info.gid = info.mtime = 0
            info.uname = info.gname = ""
            info.mode = 0o755 if info.mode & 0o111 else 0o644
            with path.open("rb") as stream:
                tar.addfile(info, stream)


def restore_sdk(archive, files, destination):
    destination.mkdir()
    seen = set()
    remaining = set(files)
    directories = {
        directory.as_posix()
        for name in files
        for directory in _safe_relative(name).parents
    }
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            parts = _safe_relative(member.name.rstrip("/")).parts
            require(parts[0] == "sdk", f"Unexpected archive prefix: {member.name}")
            relative = "/".join(parts[1:]) or "."
            require(relative.casefold() not in seen, f"Duplicate archive entry: {relative}")
            seen.add(relative.casefold())
            if member.isdir():
                require(relative in directories, f"Unexpected SDK directory: {relative}")
                continue
            require(member.isreg() and not member.issparse() and relative in remaining,
                    f"Unexpected SDK file: {relative}")
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, target.open("xb") as stream:
                shutil.copyfileobj(source, stream, 1024 * 1024)
            target.chmod(0o755 if member.mode & 0o111 else 0o644)
            check_hash(target, files[relative])
            remaining.remove(relative)
    require(not remaining, f"Missing SDK files: {sorted(remaining)}")


def install_and_load(directory, sdk, wheel, build_report, env_lock, runtime_lock, pip_python, *,
                     nccl_source=None, venv_python=Path("/usr/bin/python3"),
                     cuda_runtime_dir=None, cuda_driver_file=None):
    venv = directory / "venv"
    runtime_directory = directory / "external-runtime"
    runtime_directory.mkdir()
    nccl = runtime_directory / "libnccl.so.2"
    bundled_nccl = sdk / "lib/libnccl.so.2"
    if bundled_nccl.is_file():
        os.link(bundled_nccl, nccl)
    else:
        require(nccl_source is not None, "Recovery requires the locked external libnccl.so.2")
        expected_nccl = {digest for path, digest in runtime_lock["files"].items() if Path(path).name == nccl.name}
        require(len(expected_nccl) == 1, "External runtime lock must identify one libnccl.so.2")
        check_hash(nccl_source, expected_nccl.pop())
        shutil.copy2(nccl_source, nccl)
    external, cuda_libs = select_external_libraries(runtime_lock, nccl, cuda_runtime_dir, cuda_driver_file)
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(directory),
        "LANG": "C.UTF-8",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "LD_LIBRARY_PATH": ":".join([str(runtime_directory), *cuda_libs]),
    }

    def run(name, args):
        completed = subprocess.run(
            args, cwd=directory, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, timeout=300,
        )
        log = directory / (name + ".log")
        log.write_text(completed.stdout, encoding="utf-8")
        require(completed.returncode == 0, f"{name} failed; see {log}")
        return completed.stdout

    run("venv", [venv_python, "-m", "venv", "--without-pip", venv])
    python = venv / "bin/python"
    run("install", [pip_python, "-m", "pip", "--python", python, "install",
                    "--no-index", "--no-deps", "--no-compile", wheel])
    site = Path(run("site", [python, "-I", "-c",
                            "import sysconfig; print(sysconfig.get_path('purelib'))"]).strip())
    (site / "fixed-model-dependencies.pth").write_text(env_lock["site"] + "\n", encoding="utf-8")
    wheel_manifest = extract_wheel(
        {"wheel": wheel, "installed_root": site, "build_report": build_report}, site
    )
    output = run("import", [python, "-I", "-B", "-c", LOAD_CODE])
    [loaded] = [json.loads(line.removeprefix("RESTORED="))
                for line in output.splitlines() if line.startswith("RESTORED=")]
    require(Path(loaded["package"]) == site / "infinilm/__init__.py", "Wrong LM package")
    report = load(build_report)["wheel"]
    require(Path(loaded["extension"]) == site / report["root_extension"], "Wrong LM extension")
    mapped = {Path(path).resolve() for path in loaded["maps"]}
    project_libraries = {}
    for relative, digest in wheel_manifest["native_files"].items():
        target = (site / relative).resolve()
        require({p for p in mapped if p.name == target.name} == {target}, f"Wrong DSO: {relative}")
        check_hash(target, digest)
        if relative.startswith("infinilm/_lib/") and (sdk / "lib" / target.name).is_file():
            check_hash(sdk / "lib" / target.name, digest)
        project_libraries[str(target)] = digest
    for path in external:
        require({p for p in mapped if p.name == path.name} == {path}, f"Wrong external library: {path}")
    return {
        "package": loaded["package"],
        "installed_wheel_manifest_sha256": wheel_manifest["manifest_sha256"],
        "project_libraries": project_libraries,
        "external_libraries": {str(path): digest for path, digest in external.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--old-archive", type=Path, required=True)
    parser.add_argument("--old-build-report", type=Path, required=True)
    parser.add_argument("--old-lock", type=Path, required=True)
    parser.add_argument("--environment-lock", type=Path, required=True)
    parser.add_argument("--python-dependencies-site", type=Path,
                        help="Relocated copy of the exact dependency tree from the environment lock")
    parser.add_argument("--pip-python", type=Path, required=True)
    parser.add_argument("--venv-python", type=Path, default=Path("/usr/bin/python3"),
                        help="Python interpreter matching the frozen wheel's tag")
    parser.add_argument("--cuda-runtime-dir", type=Path,
                        help="Directory of the exact frozen CUDA BLAS and runtime libraries")
    parser.add_argument("--cuda-driver-file", type=Path,
                        help="Path to the installed host driver binary matching the frozen hash")
    parser.add_argument("--build-locks-root", type=Path,
                        help="Relocated old/ and new/ directories containing the two original build locks")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for field, path in vars(args).items():
        if path is not None:
            setattr(args, field, path.absolute())
    args.output.mkdir()
    report_path = args.output / "report.json"
    result = {"status": "RUNNING", "sdk_qualified": False, "versions": {},
              "tool_sha256": sha256_file(__file__),
              "scope": "Offline SDK and LM wheel installation and import, with GPU hidden."}
    write_json(report_path, result)
    try:
        old = load(args.old_lock)
        environment = verify_python_dependencies(load(args.environment_lock), args.python_dependencies_site)
        runtime_lock = args.old_archive / "external-runtime.lock.json"
        check_hash(runtime_lock, old["external_runtime_lock_sha256"])
        runtime = load(runtime_lock)
        shutil.copyfile(runtime_lock, args.output / runtime_lock.name)
        shutil.copyfile(args.environment_lock, args.output / "environment.lock.json")
        result["external_runtime_lock_sha256"] = sha256_file(runtime_lock)
        result["environment_lock_sha256"] = sha256_file(args.environment_lock)
        result["python_dependencies_site"] = environment["site"]
        assembly = load(args.candidate / "sdk-assembly/report.json")
        require(assembly["status"] == "ASSEMBLED_AND_AUDITED", "Candidate SDK has no assembly audit")
        builds = {"old": args.old_build_report, "new": args.candidate / "lm-build/report.json"}
        for label, build in builds.items():
            directory = args.output / label
            directory.mkdir()
            build_record = load(build)
            require(build_record["status"] == "BUILT_AND_IMPORTED", f"Incomplete {label} LM build")
            wheel_record = build_record["wheel"]
            filename = _safe_relative(wheel_record["filename"])
            require(len(filename.parts) == 1, "Invalid wheel filename")
            if label == "old":
                bundle = args.old_archive
                archive = bundle / "sdk.tar.gz"
                wheel = bundle / filename
                files = load(bundle / "sdk.manifest.json")["files"]
                require(manifest_digest(files) == old["restored_sdk_manifest_sha256"],
                        "Old SDK manifest changed")
                check_hash(archive, old["archives"][archive.name])
                check_hash(wheel, old["archives"][wheel.name])
            else:
                bundle = directory / "bundle"
                bundle.mkdir()
                archive = bundle / "sdk.tar.gz"
                wheel = bundle / filename
                files = {name: item["sha256"] for name, item in assembly["files"].items()}
                sdk = args.candidate / "sdk"
                require(manifest_digest(files) == assembly["manifest_sha256"]
                        and tree_manifest(sdk) == files, "Candidate SDK differs from assembly")
                make_archive(sdk, files, archive)
                shutil.copyfile(build.parent / "dist" / filename, wheel)
                write_json(bundle / "sdk.manifest.json",
                           {"files": files, "manifest_sha256": manifest_digest(files)})
            lock_dir = args.build_locks_root / label if args.build_locks_root is not None else None
            build_locks = verify_build_inputs(directory, build_record, files, lock_dir)
            check_hash(wheel, wheel_record["wheel_sha256"])
            restored = directory / "sdk"
            restore_sdk(archive, files, restored)
            persisted_build = directory / "lm-build.json"
            shutil.copyfile(build, persisted_build)
            installed = install_and_load(directory, restored, wheel, persisted_build,
                                         environment, runtime, args.pip_python,
                                         nccl_source=args.output / "old" / "sdk" / "lib/libnccl.so.2",
                                         venv_python=args.venv_python, cuda_runtime_dir=args.cuda_runtime_dir,
                                         cuda_driver_file=args.cuda_driver_file)
            result["versions"][label] = {
                "archive": str(archive), "archive_sha256": sha256_file(archive),
                "restored_sdk": str(restored), "sdk_files": len(files),
                "sdk_manifest_sha256": manifest_digest(files), "wheel": str(wheel),
                "wheel_sha256": wheel_record["wheel_sha256"], "build_lock_sha256": build_locks,
                **installed,
            }
            write_json(report_path, result)
        result["status"] = "BOTH_ARCHIVED_RELEASES_RESTORED_AND_IMPORTED"
    except BaseException as error:
        result.update(status="FAILED", error=repr(error))
        raise
    finally:
        write_json(report_path, result)


if __name__ == "__main__":
    main()
