#!/usr/bin/env python3
"""Build the unchanged fixed LM through its own Xmake and PEP 517 entry points.

Preparation copies verified fixed sources and gitlinks into a fresh work tree.
Execution consumes an installed SDK. No missing operator stubs, source patches,
network package installation, model tests, or performance claims are provided.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import zipfile

VERIFICATION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VERIFICATION))
from conformance.baseline_build import _run  # noqa: E402
from conformance.sources import (  # noqa: E402
    _no_symlink,
    _safe_relative,
    check_sources,
    manifest_digest,
    read_lock,
    sha256_file,
    tree_manifest,
    write_json_new,
)

DEPENDENCIES = {
    "json": {
        "repository": "nlohmann/json",
        "revision": "5ed07097faa6c50199c4a3b66e5ed37d4fbfccc2",
    },
    "spdlog": {
        "repository": "gabime/spdlog",
        "revision": "88a0e07ad5bb3e2651cd5613530b3f06a15fc400",
    },
}
PACKAGES = {
    "pybind11": "3.0.4",
    "setuptools": "80.9.0",
    "wheel": "0.45.1",
    "packaging": "25.0",
}
FIELDS = {
    "source_root",
    "source_lock",
    "dependencies_root",
    "dependencies_lock",
    "sdk_prefix",
    "environment_root",
    "xmake",
    "output_root",
    "jobs",
}
TOOLKIT_ENV = {
    "cuda_root": "CUDA_HOME",
    "neuware_root": "NEUWARE_HOME",
    "ascend_root": "ASCEND_HOME_PATH",
}
OPTIONAL_PATHS = {"runtime_library_dir"}
SCOPE = "Unmodified fixed LM native build, wheel packaging and native import only"
ALLOW_OUTPUT = (
    ".xmake/",
    "build/",
    "dist/",
    "python/infinilm/_lib/",
    "python/infinilm/licenses/",
    "python/InfiniLM.egg-info/",
    "python/infinilm.egg-info/",
)


def _config(config):
    if (
        not isinstance(config, dict)
        or set(config) - TOOLKIT_ENV.keys() - OPTIONAL_PATHS != FIELDS
    ):
        raise ValueError("LM build config fields differ from the documented API")
    if len(config.keys() & TOOLKIT_ENV.keys()) != 1:
        raise ValueError("LM build requires exactly one accelerator toolkit root")
    if type(config["jobs"]) is not int or not 1 <= config["jobs"] <= 64:
        raise ValueError("jobs must be an integer in 1..64")
    paths = {}
    for key in config.keys() - {"jobs"}:
        value = config[key]
        if (
            not isinstance(value, str)
            or not Path(value).is_absolute()
            or any(c in value for c in "\0\n\r;\"'\\")
        ):
            raise ValueError(
                f"{key}: Linux absolute path without shell/Lua metacharacters required"
            )
        paths[key] = _no_symlink(value)
    out = paths["output_root"]
    for key, path in paths.items():
        if key != "output_root" and (
            out == path or out in path.parents or path in out.parents
        ):
            raise ValueError("Build output must not overlap input roots")
    return paths


def _source_inputs(paths):
    source = check_sources(paths["source_root"], paths["source_lock"])
    deps = check_sources(
        paths["dependencies_root"], paths["dependencies_lock"], projects=DEPENDENCIES
    )
    if source["status"] != "verified" or deps["status"] != "verified":
        raise ValueError("Fixed LM source or gitlink integrity mismatch")
    lm = read_lock(paths["source_lock"])["projects"]["InfiniLM"]["files"]
    deps_lock = read_lock(paths["dependencies_lock"], projects=DEPENDENCIES)
    combined = dict(lm)
    for name, record in deps_lock["projects"].items():
        combined.update(
            {
                f"third_party/{name}/{key}": value
                for key, value in record["files"].items()
            }
        )
    inputs = {
        "source": source,
        "dependencies": deps,
        "source_lock_sha256": sha256_file(paths["source_lock"]),
        "dependencies_lock_sha256": sha256_file(paths["dependencies_lock"]),
    }
    if "runtime_library_dir" in paths:
        files = tree_manifest(paths["runtime_library_dir"])
        if not files:
            raise ValueError("Additional runtime library directory is empty")
        inputs["additional_runtime"] = {
            "files": files,
            "manifest_sha256": manifest_digest(files),
        }
    return inputs, combined


def verify_work_sources(work, expected):
    """Allow build outputs, but reject every original-file change or extra source."""
    actual = tree_manifest(work)
    changed = sorted(p for p, digest in expected.items() if actual.get(p) != digest)
    added = []
    for path in actual.keys() - expected.keys():
        if path.startswith(ALLOW_OUTPUT) or path == "xmake-requires.lock":
            continue
        if re.fullmatch(r"python/_infinilm\.[^/]+\.(?:so|pyd)", path):
            continue
        added.append(path)
    if changed or added:
        raise ValueError(
            f"LM work source changed: changed={changed[:10]}, unexpected={sorted(added)[:10]}"
        )
    return {
        "status": "verified",
        "tracked_and_gitlink_files": len(expected),
        "manifest_sha256": manifest_digest(expected),
        "generated_files": len(actual) - len(expected),
    }


def environment_snapshot(root):
    lock_path = root / "python-wheels.lock.json"
    lock = json.loads(lock_path.read_text())
    records = lock.get("packages", [])
    if (
        len(records) != len(PACKAGES)
        or {p["name"]: p["version"] for p in records} != PACKAGES
    ):
        raise ValueError("LM environment must contain the exact reviewed build wheels")
    for record in records:
        _safe_relative(record["filename"])
        if sha256_file(root / "wheels" / record["filename"]) != record["sha256"]:
            raise ValueError("LM build wheel archive hash mismatch")
    development = json.loads((root / "python-development.lock.json").read_text())
    python_header = Path(development["headers"]["Python.h"]["source"])
    for record in [*development["headers"].values(), development["library"]]:
        path = Path(record.get("source", record.get("path")))
        if sha256_file(path) != record["sha256"]:
            raise ValueError("Python development input changed")
    if (
        sha256_file(development["python_executable"])
        != development["python_executable_sha256"]
    ):
        raise ValueError("Python interpreter input changed")
    for name in ("python", "python3", "python3.12"):
        if (
            sha256_file(root / "venv/bin" / name)
            != development["python_executable_sha256"]
        ):
            raise ValueError(
                "Virtual environment interpreter differs from the fixed Python executable"
            )
    site = root / "venv/lib/python3.12/site-packages"
    pybind = site / "pybind11/include/pybind11/pybind11.h"
    if (
        not pybind.is_file()
        or not (site / "pybind11-3.0.4.dist-info/METADATA").is_file()
    ):
        raise ValueError("Installed pybind11 3.0.4 headers/metadata missing")
    pybind_wheel = next(record for record in records if record["name"] == "pybind11")
    with zipfile.ZipFile(root / "wheels" / pybind_wheel["filename"]) as archive:
        official = {
            name.removeprefix("pybind11/include/"): hashlib.sha256(
                archive.read(name)
            ).hexdigest()
            for name in archive.namelist()
            if name.startswith("pybind11/include/") and not name.endswith("/")
        }
    if not official or tree_manifest(site / "pybind11/include") != official:
        raise ValueError("Installed pybind11 headers differ from the official wheel")
    files = tree_manifest(site)
    return {
        "wheel_lock_sha256": sha256_file(lock_path),
        "development_lock_sha256": sha256_file(root / "python-development.lock.json"),
        "installed_site_manifest_sha256": manifest_digest(files),
        "installed_site_file_count": len(files),
        "pybind_include": str(site / "pybind11/include"),
        "python_include": str(python_header.parent),
    }


def _toolkit(paths):
    key = next(key for key in TOOLKIT_ENV if key in paths)
    return paths[key], TOOLKIT_ENV[key]


def _runtime_library_path(paths):
    toolkit, _ = _toolkit(paths)
    paths_to_load = [toolkit / "lib64"]
    if "ascend_root" in paths:
        driver = Path("/usr/local/Ascend/driver/lib64")
        paths_to_load.extend((driver / "driver", driver / "common"))
    if "runtime_library_dir" in paths:
        paths_to_load.append(paths["runtime_library_dir"])
    return ":".join(map(str, paths_to_load))


def _environment(paths):
    output, root = paths["output_root"], paths["environment_root"]
    prefix = paths["sdk_prefix"]
    toolkit, toolkit_variable = _toolkit(paths)
    return {
        "PATH": f"{root / 'venv/bin'}:{paths['xmake'].parent}:/usr/bin:/bin:{toolkit / 'bin'}",
        "HOME": str(output / "home"),
        "TMPDIR": str(output / "tmp"),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PIP_NO_INDEX": "1",
        "XMAKE_ROOT": "y",
        "XMAKE_GLOBALDIR": str(output / "xmake-global"),
        "XMAKE_COLORTERM": "nocolor",
        "XMAKE_PKG_CACHEDIR": str(output / "xmake-package-cache"),
        "INFINI_ROOT": str(prefix),
        "INFINILM_CXX11_ABI": "0",
        toolkit_variable: str(toolkit),
        "CC": "/usr/bin/gcc",
        "CXX": "/usr/bin/g++",
        "LD_LIBRARY_PATH": f"{prefix / 'lib'}:{_runtime_library_path(paths)}",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
    }


def _package_recipe(root):
    # This only installs real, separately verified official wheel headers. It is
    # external package configuration, never a modification to the LM project.
    include = root / "venv/lib/python3.12/site-packages/pybind11/include/pybind11"
    return f'''package("pybind11")
    set_kind("library", {{headeronly = true}})
    set_homepage("https://github.com/pybind/pybind11")
    set_description("Verified official pybind11 3.0.4 wheel headers")
    set_license("BSD-3-Clause")
    add_versions("3.0.4", "961720ee652da51d531b7b2451a6bd2bc042b0106e6d9baa48ecb7d58034ce63")
    on_install(function (package)
        os.mkdir(package:installdir("include"))
        os.cp("{include}", package:installdir("include"))
    end)
    on_test(function (package)
        assert(os.isfile(package:installdir("include/pybind11/pybind11.h")))
    end)
package_end()
'''


def prepare(config):
    paths = _config(config)
    if paths["output_root"].exists():
        raise ValueError("LM output_root must be fresh")
    inputs, expected = _source_inputs(paths)
    environment = environment_snapshot(paths["environment_root"])
    out = paths["output_root"]
    out.mkdir(parents=True)
    for name in ("home", "tmp", "logs", "dist"):
        (out / name).mkdir()
    work = out / "source"
    shutil.copytree(paths["source_root"] / "InfiniLM", work)
    for name in DEPENDENCIES:
        target = work / "third_party" / name
        shutil.copytree(paths["dependencies_root"] / name, target, dirs_exist_ok=True)
    verified = verify_work_sources(work, expected)
    recipe = out / "package-repository/packages/p/pybind11/xmake.lua"
    recipe.parent.mkdir(parents=True)
    recipe.write_text(_package_recipe(paths["environment_root"]), encoding="utf-8")
    shutil.copy2(Path(__file__).resolve(), out / "builder-source.py")
    report = {
        "format_version": 1,
        "status": "PREPARED",
        "scope": SCOPE,
        "lm_built": False,
        "sdk_qualified": False,
        "config": config,
        "inputs": inputs,
        "environment": environment,
        "work_sources": verified,
        "xmake_sha256": sha256_file(paths["xmake"]),
        "package_recipe_sha256": sha256_file(recipe),
        "builder_sha256": sha256_file(Path(__file__).resolve()),
    }
    write_json_new(out / "prepare.json", report)
    return report


def installed_snapshot(prefix):
    required = (
        "include/infini/ops.h",
        "include/infini/rt.h",
        "include/infiniccl/comm.h",
        "lib/libinfiniops.so",
        "lib/libinfinirt.so",
        "lib/libinfiniccl.so",
        "share/licenses/InfiniOps/LICENSE",
        "share/licenses/InfiniOps/THIRD_PARTY.txt",
    )
    for relative in required:
        path = prefix / relative
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing required installed LM input: {relative}")
        if relative.endswith(".so") and path.open("rb").read(4) != b"\x7fELF":
            raise ValueError(f"Installed runtime is not ELF: {relative}")
    files = {}
    for directory in ("include", "lib", "share/licenses/InfiniOps"):
        for path in sorted((prefix / directory).rglob("*"), key=lambda p: p.as_posix()):
            if path.is_file():
                resolved = path.resolve(strict=True)
                if not resolved.is_relative_to(prefix.resolve()):
                    raise ValueError("Installed SDK file resolves outside the prefix")
                files[path.relative_to(prefix).as_posix()] = sha256_file(resolved)
    return {
        "prefix": str(prefix),
        "files": files,
        "manifest_sha256": manifest_digest(files),
    }


def audit_wheel(wheel, sdk_files):
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Wheel contains duplicate entries")
        for name in names:
            _safe_relative(name.rstrip("/"))
        extensions = [
            name for name in names if re.fullmatch(r"_infinilm\.[^/]+\.so", name)
        ]
        if len(extensions) != 1 or not archive.read(extensions[0]).startswith(
            b"\x7fELF"
        ):
            raise ValueError(
                "Wheel must contain exactly one real root _infinilm extension"
            )
        required = [
            "infinilm/_lib/libinfinilm_runtime.so",
            "infinilm/licenses/InfiniOps/LICENSE",
            "infinilm/licenses/InfiniOps/THIRD_PARTY.txt",
        ]
        if any(name not in names for name in required):
            raise ValueError("Wheel is missing runtime or redistribution notices")
        for name in ("libinfiniops.so", "libinfinirt.so", "libinfiniccl.so"):
            data = archive.read("infinilm/_lib/" + name)
            if hashlib.sha256(data).hexdigest() != sdk_files["lib/" + name]:
                raise ValueError(
                    f"Wheel SDK runtime differs from consumed installation: {name}"
                )
        native = {
            name: hashlib.sha256(archive.read(name)).hexdigest()
            for name in names
            if name.endswith(".so")
        }
        return {
            "wheel_sha256": sha256_file(wheel),
            "filename": wheel.name,
            "root_extension": extensions[0],
            "native_files": native,
            "scope": "Packaging audit; system and accelerator runtime dependencies remain required",
        }


def isolated_native_import(
    paths, wheel_report, sdk_files, *, evidence_name="native-import"
):
    """Load packaged project libraries without letting the SDK fill wheel gaps."""
    out, prefix = paths["output_root"], paths["sdk_prefix"]
    extracted = out / "wheel-extracted"
    external = out / "external-runtime"
    external.mkdir(exist_ok=False)
    # Fixed LM uses accelerator and communication libraries from the runtime.
    nccl = prefix / "lib/libnccl.so.2"
    if nccl.is_file():
        if sha256_file(nccl.resolve()) != sdk_files["lib/libnccl.so.2"]:
            raise ValueError("External NCCL differs from the consumed SDK input")
        shutil.copy2(nccl, external / "libnccl.so.2")
    env = _environment(paths)
    env.pop("INFINI_ROOT", None)
    env["LD_LIBRARY_PATH"] = f"{external}:{_runtime_library_path(paths)}"
    script = (
        "import sys,json,pathlib;sys.path.insert(0,"
        + repr(str(extracted))
        + ");import _infinilm;"
        "paths=[s.split(None,5)[-1].strip() for s in pathlib.Path('/proc/self/maps').read_text().splitlines() if len(s.split(None,5))==6];"
        "print('INFINILM_LOADED_JSON='+json.dumps({'extension':_infinilm.__file__,'mapped_files':sorted(set(p for p in paths if p.startswith('/')))}))"
    )
    # -I ignores PYTHON* environment variables, including the cache-write guard.
    argv = [
        str(paths["environment_root"] / "venv/bin/python"),
        "-I",
        "-B",
        "-c",
        script,
    ]
    log = out / "logs" / (evidence_name + ".log")
    result = _run(argv, cwd=out, env=env, log_path=log, timeout=120)
    if result["returncode"] != 0:
        raise ValueError("SDK-isolated wheel native import failed; see " + str(log))
    records = [
        line.removeprefix("INFINILM_LOADED_JSON=")
        for line in log.read_text().splitlines()
        if line.startswith("INFINILM_LOADED_JSON=")
    ]
    if len(records) != 1:
        raise ValueError("Native loader did not report one real module/maps record")
    loaded = json.loads(records[0])
    if (
        Path(loaded["extension"]).resolve()
        != (extracted / wheel_report["root_extension"]).resolve()
    ):
        raise ValueError("Imported root extension does not belong to the built wheel")
    mapped = [Path(p).resolve() for p in loaded["mapped_files"]]
    if any(path.is_relative_to(prefix.resolve()) for path in mapped):
        raise ValueError("Wheel import used a library from the source SDK prefix")
    project = {}
    for relative, digest in wheel_report["native_files"].items():
        expected = (extracted / relative).resolve()
        matches = [path for path in mapped if path.name == expected.name]
        if matches != [expected] or sha256_file(expected) != digest:
            raise ValueError(
                "Wheel native library is missing or loaded from elsewhere: " + relative
            )
        project[relative] = str(expected)
    return {
        "scope": "wheel native load with external accelerator and system libraries",
        "sdk_prefix_used_for_loading": False,
        "project_library_paths": project,
        "mapped_files": loaded["mapped_files"],
        "command": {"argv": argv, "log": str(log), **result},
    }


def build(config):
    paths = _config(config)
    out = paths["output_root"]
    if not out.exists():
        prepare(config)
    prepared = json.loads((out / "prepare.json").read_text())
    if prepared["config"] != config or (out / "report.json").exists():
        raise ValueError("Prepared config changed or completed result already exists")
    if prepared["builder_sha256"] != sha256_file(Path(__file__).resolve()):
        raise ValueError("Builder changed since source preparation")
    inputs, expected = _source_inputs(paths)
    if (
        inputs != prepared["inputs"]
        or environment_snapshot(paths["environment_root"]) != prepared["environment"]
    ):
        raise ValueError("Prepared source or build environment changed")
    recipe = out / "package-repository/packages/p/pybind11/xmake.lua"
    if (
        sha256_file(recipe) != prepared["package_recipe_sha256"]
        or sha256_file(paths["xmake"]) != prepared["xmake_sha256"]
    ):
        raise ValueError("Prepared package recipe or Xmake changed")
    work = out / "source"
    verify_work_sources(work, expected)
    sdk = installed_snapshot(paths["sdk_prefix"])
    report = {
        "format_version": 1,
        "scope": SCOPE,
        "status": "RUNNING",
        "lm_built": False,
        "sdk_qualified": False,
        "config": config,
        "builder_sha256": sha256_file(Path(__file__).resolve()),
        "inputs_before": inputs,
        "sdk_before": sdk,
        "environment_before": prepared["environment"],
        "commands": [],
        "errors": [],
    }
    env = _environment(paths)
    report["environment"] = env
    python, xmake = (
        str(paths["environment_root"] / "venv/bin/python"),
        str(paths["xmake"]),
    )
    commands = [
        (
            "xmake-repository",
            [
                xmake,
                "repo",
                "--add",
                "--global",
                "fixed-pybind11",
                str(out / "package-repository"),
            ],
        ),
        (
            "configure",
            [
                xmake,
                "f",
                "-y",
                "-m",
                "release",
                "--cxx11-abi=0",
                "--policies=package.precompiled:n,network.mode:private",
                "--cc=/usr/bin/gcc",
                "--cxx=/usr/bin/g++",
                f"--includedirs={prepared['environment']['python_include']}",
                f"--builddir={out / 'build'}",
            ],
        ),
    ]
    for target in ("infinilm_runtime", "_infinilm"):
        commands.extend(
            [
                (
                    target + "-build",
                    [xmake, "build", "-j", str(config["jobs"]), "-vD", target],
                ),
                (target + "-install", [xmake, "install", target]),
            ]
        )
    commands.append(
        (
            "wheel",
            [
                python,
                "-m",
                "pip",
                "wheel",
                "--no-build-isolation",
                "--no-deps",
                "--no-index",
                "--wheel-dir",
                str(out / "dist"),
                str(work),
            ],
        )
    )
    try:
        for name, argv in commands:
            log = out / "logs" / (name + ".log")
            result = _run(argv, cwd=work, env=env, log_path=log, timeout=7200)
            report["commands"].append(
                {"id": name, "argv": argv, "log": str(log), **result}
            )
            if result["returncode"] != 0:
                raise ValueError(f"Original LM build command failed: {name}")
        wheels = list((out / "dist").glob("*.whl"))
        if len(wheels) != 1:
            raise ValueError("Expected exactly one LM wheel")
        report["wheel"] = audit_wheel(wheels[0], sdk["files"])
        target = out / "wheel-extracted"
        target.mkdir()
        with zipfile.ZipFile(wheels[0]) as archive:
            archive.extractall(
                target
            )  # All member paths were validated by audit_wheel.
        report["native_load"] = isolated_native_import(
            paths, report["wheel"], sdk["files"]
        )
        report["commands"].append(
            {"id": "native-import", **report["native_load"]["command"]}
        )
    except (Exception, KeyboardInterrupt) as error:
        report["errors"].append(f"{type(error).__name__}: {error}")
    finally:
        try:
            report["work_sources_after"] = verify_work_sources(work, expected)
            report["inputs_after"], _ = _source_inputs(paths)
            report["sdk_after"] = installed_snapshot(paths["sdk_prefix"])
            report["environment_after"] = environment_snapshot(
                paths["environment_root"]
            )
            if (
                report["inputs_after"] != inputs
                or report["sdk_after"] != sdk
                or report["environment_after"] != prepared["environment"]
            ):
                raise ValueError("LM inputs changed during the build")
            if sha256_file(Path(__file__).resolve()) != report["builder_sha256"]:
                raise ValueError("Builder source changed during execution")
        except Exception as error:
            report["errors"].append(f"Post-build integrity: {error}")
        report["lm_built"] = not report["errors"] and "wheel" in report
        report["status"] = "BUILT_AND_IMPORTED" if report["lm_built"] else "FAILED"
        write_json_new(out / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        report = prepare(config) if args.prepare_only else build(config)
        print(
            json.dumps(
                {
                    key: report[key]
                    for key in ("status", "scope", "lm_built", "sdk_qualified")
                },
                indent=2,
            )
        )
        return 0 if report["status"] in ("PREPARED", "BUILT_AND_IMPORTED") else 1
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(
            json.dumps(
                {
                    "status": "INVALID",
                    "lm_built": False,
                    "sdk_qualified": False,
                    "error": str(error),
                }
            )
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
