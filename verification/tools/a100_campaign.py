#!/usr/bin/env python3
"""Inspect A100 validation jobs and preserve their locked controllers and inputs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile, ZipInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conformance.cuda_admission import probe_cuda
from conformance.io import read_json, write_json
from conformance.sources import _no_symlink, _safe_relative, sha256_file


LOCK_MEMBER = "a100-campaign.lock.json"
MAX_INPUT_BYTES = 8 * 1024 * 1024
MAX_BUNDLE_BYTES = 64 * 1024 * 1024


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def validate_paths(rows):
    require(isinstance(rows, dict) and rows, "Missing frozen files")
    folded = set()
    for name, identity in rows.items():
        path = _safe_relative(name).as_posix().casefold()
        require(path not in folded, f"Case-colliding path: {name}")
        folded.add(path)
        require(isinstance(identity, dict) and set(identity) == {"bytes", "sha256"}
                and type(identity["bytes"]) is int and identity["bytes"] >= 0
                and isinstance(identity["sha256"], str)
                and re.fullmatch("[0-9a-f]{64}", identity["sha256"]), f"Invalid identity for {name}")
    for name in folded:
        require(not any(parent.as_posix() in folded for parent in Path(name).parents),
                f"File conflicts with a parent path: {name}")


def load_lock(path):
    lock = read_json(_no_symlink(path))
    require(isinstance(lock, dict) and type(lock.get("schema_version")) is int
            and lock["schema_version"] == 1, "Unsupported A100 campaign lock")
    files, artifacts = lock["files"], lock["artifacts"]
    validate_paths(files)
    validate_paths(artifacts)
    require(not set(files) & set(artifacts) and LOCK_MEMBER not in files, "Duplicate campaign input")
    require(all(value["bytes"] <= MAX_INPUT_BYTES for value in files.values())
            and sum(value["bytes"] for value in files.values()) <= MAX_BUNDLE_BYTES,
            "Campaign recipe exceeds the size limit")
    require(isinstance(lock["jobs"], dict) and lock["jobs"], "Missing campaign jobs")
    scripts = set()
    for label, row in lock["jobs"].items():
        require(isinstance(label, str) and re.fullmatch("[a-z0-9-]+", label)
                and isinstance(row, dict) and set(row) == {"script", "status"},
                f"Invalid campaign job: {label}")
        require(row["script"] in files and Path(row["script"]).suffix == ".py" and row["script"] not in scripts,
                f"Unfrozen or duplicate controller: {label}")
        scripts.add(row["script"])
        require(_safe_relative(row["status"]).suffix == ".json" and row["status"] not in files,
                f"Invalid live status path: {label}")
    return lock


def input_path(root, name):
    return _no_symlink(root / _safe_relative(name))


def verify_file(path, identity):
    metadata = path.stat()
    require(stat.S_ISREG(metadata.st_mode) and metadata.st_size == identity["bytes"],
            f"Wrong input type or size: {path}")
    require(sha256_file(path) == identity["sha256"], f"Input hash differs: {path}")


def owned_processes(proc_dir, scripts, controller_scope=None):
    running = {str(path): [] for path in scripts}
    script_names = {Path(path).name for path in running}
    for node in proc_dir.glob("[0-9]*"):
        try:
            if node.stat().st_uid != os.getuid():
                continue
            process_state = (node / "stat").read_text().rsplit(") ", 1)[1].split()[0]
            if process_state in {"Z", "X"}:
                continue
            argv = [os.fsdecode(arg) for arg in (node / "cmdline").read_bytes().split(b"\0") if arg]
        except (OSError, IndexError):
            continue
        if not argv or re.fullmatch(r"python(?:\d+(?:\.\d+)?)?", Path(argv[0]).name) is None:
            continue
        script = next((arg for arg in argv[1:] if arg not in {"-B", "-I", "-S", "-O", "-OO", "-u"}), None)
        if script is None or script.startswith("-"):
            continue
        name = Path(script).name
        is_controller = name.startswith("run-") and name.endswith(".py")
        if not os.path.isabs(script) and (name in script_names or (controller_scope and is_controller)):
            try:
                # Controllers started from their own run directory also use
                # relative script arguments. A basename alone is insufficient.
                script = os.path.normpath(os.path.join(os.readlink(node / "cwd"), script))
            except OSError:
                continue
        elif controller_scope is not None:
            script = os.path.normpath(script)
        if script in running or (controller_scope and is_controller and Path(script).is_relative_to(controller_scope)):
            running.setdefault(script, []).append(int(node.name))
    return running


def cuda_readiness():
    command = ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader,nounits"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=20, check=True)
    devices = result.stdout.split()
    require(len(devices) == 8, "The validation environment must expose eight GPU UUIDs")
    return probe_cuda(devices)


def capture_status(root, lock, *, verify_artifacts=False, check_cuda=False, proc_dir=Path("/proc"),
                   controller_scope=None):
    root = _no_symlink(root)
    require(proc_dir.is_dir() and hasattr(os, "getuid"), "Live job inspection requires Linux procfs")
    scripts = {label: input_path(root, row["script"]) for label, row in lock["jobs"].items()}
    if controller_scope is not None:
        controller_scope = _no_symlink(controller_scope)
        require(controller_scope.is_dir() and controller_scope.is_relative_to(root),
                "Controller scope must be a directory within the campaign root")
    live = owned_processes(proc_dir, scripts.values(), controller_scope)
    observed = {}
    for label, spec in lock["jobs"].items():
        row = {"controller": spec["script"], "matching_live_pids": sorted(live[str(scripts[label])])}
        try:
            verify_file(scripts[label], lock["files"][spec["script"]])
            report = input_path(root, spec["status"])
            if report.is_file():
                data = read_json(report)
                require(isinstance(data.get("status"), str), "Missing reported job state")
                row.update(reported_status=data["status"], report_path=spec["status"])
            row["identity"] = "VERIFIED"
        except (ValueError, OSError) as error:
            row.update(identity="INVALID", error=str(error))
        observed[label] = row
    artifacts = {}
    if verify_artifacts:
        for name, identity in lock["artifacts"].items():
            try:
                verify_file(input_path(root, name), identity)
                artifacts[name] = "VERIFIED"
            except (ValueError, OSError) as error:
                artifacts[name] = str(error)
    result = {
        "status": "CAMPAIGN_OBSERVED", "jobs": observed, "artifacts": artifacts,
        "cuda": cuda_readiness() if check_cuda else {"status": "NOT_PROBED"},
        "sdk_qualified": False,
    }
    if controller_scope is not None:
        unlocked = live.keys() - {str(path) for path in scripts.values()}
        result["unlocked_live_controllers"] = {
            Path(path).relative_to(root).as_posix(): sorted(live[path]) for path in sorted(unlocked)
        }
        if unlocked:
            result["status"] = "LIVE_CONTROLLERS_MISSING_FROM_LOCK"
    return result


def zip_record(name, content, archive):
    info = ZipInfo(name)
    info.compress_type = ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = (stat.S_IFREG | 0o644) << 16
    archive.writestr(info, content)


def read_locked_bytes(path, identity):
    require(stat.S_ISREG(path.stat().st_mode), f"Not a regular input: {path}")
    with path.open("rb") as stream:
        data = stream.read(identity["bytes"] + 1)
    require(len(data) == identity["bytes"] and hashlib.sha256(data).hexdigest() == identity["sha256"],
            f"Input differs from lock: {path}")
    return data


def pack(root, lock_path, lock, output):
    data = {name: read_locked_bytes(input_path(root, name), identity) for name, identity in lock["files"].items()}
    data[LOCK_MEMBER] = _no_symlink(lock_path).read_bytes()
    with _no_symlink(output).open("xb") as stream, ZipFile(stream, mode="w", compression=ZIP_DEFLATED) as archive:
        for name, content in sorted(data.items()):
            zip_record(name, content, archive)
    return {"status": "CAMPAIGN_PACKED", "files": len(data) - 1, "archive_sha256": sha256_file(output)}


def checked_bundle(archive_path, lock_path, lock):
    embedded = _no_symlink(lock_path).read_bytes()
    expected = {**lock["files"], LOCK_MEMBER: {"bytes": len(embedded), "sha256": hashlib.sha256(embedded).hexdigest()}}
    result = {}
    with ZipFile(_no_symlink(archive_path)) as archive:
        for info in archive.infolist():
            name = _safe_relative(info.filename).as_posix()
            require(name in expected and name not in result and not info.is_dir()
                    and stat.S_IFMT(info.external_attr >> 16) == stat.S_IFREG,
                    f"Unexpected campaign archive entry: {name}")
            identity = expected[name]
            require(info.file_size == identity["bytes"], f"Wrong archive entry size: {name}")
            content = archive.read(info)
            require(hashlib.sha256(content).hexdigest() == identity["sha256"], f"Wrong archive entry hash: {name}")
            result[name] = content
    require(set(result) == set(expected), "Missing campaign archive entries")
    return result


def restore(archive, lock_path, lock, destination):
    data = checked_bundle(archive, lock_path, lock)
    root = _no_symlink(destination)
    root.mkdir()
    for name, content in data.items():
        target = input_path(root, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(content)
    return {"status": "CAMPAIGN_RESTORED", "files": len(data) - 1, "archive_sha256": sha256_file(archive)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path,
                        default=Path(__file__).resolve().parents[1] / "baseline/a100-campaign-recovery.lock.json")
    sub = parser.add_subparsers(dest="verb", required=True)
    status = sub.add_parser("status")
    status.add_argument("--root", type=Path, required=True)
    status.add_argument("--output", type=Path)
    status.add_argument("--verify-artifacts", action="store_true")
    status.add_argument("--check-cuda", action="store_true")
    status.add_argument("--controller-scope", type=Path,
                        help="require all live run-*.py controllers in this directory tree to be locked")
    freeze = sub.add_parser("pack")
    freeze.add_argument("--root", type=Path, required=True)
    freeze.add_argument("--archive", type=Path, required=True)
    unpack = sub.add_parser("restore")
    unpack.add_argument("--archive", type=Path, required=True)
    unpack.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        lock = load_lock(args.lock)
        if args.verb == "status":
            result = capture_status(args.root, lock, check_cuda=args.check_cuda,
                                    verify_artifacts=args.verify_artifacts, controller_scope=args.controller_scope)
            if args.output:
                write_json(args.output, result)
        elif args.verb == "pack":
            result = pack(args.root, args.lock, lock, args.archive)
        else:
            result = restore(args.archive, args.lock, lock, args.destination)
    except (ValueError, OSError, KeyError, TypeError, BadZipFile, subprocess.SubprocessError) as error:
        print(json.dumps({"status": "INVALID", "error": str(error)}), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    if args.verb == "status" and (result["status"] != "CAMPAIGN_OBSERVED"
                                  or any(job["identity"] == "INVALID" for job in result["jobs"].values())
                                  or any(status != "VERIFIED" for status in result["artifacts"].values())):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
