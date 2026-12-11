#!/usr/bin/env python3
"""Isolated fixed-LM model-API wall-time observations, never release approval.

The fixed native forward already copies sampled IDs to CPU and synchronizes its
rank-0 stream. We preserve that behavior. The runner adds no token readback,
validation, logging or synchronization inside the decode loop. Only the prefill
and whole-decode boundaries drain every participating device.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time
import traceback
import zipfile

VERIFICATION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VERIFICATION))
from conformance.sources import (  # noqa: E402
    _no_symlink,
    _safe_relative,
    manifest_digest,
    sha256_file,
    tree_manifest,
)

LM_REVISION = "1b005e15ad3a0f965935a645d46f3b69abe12314"
LM_API_HASH = "e3d2fac834998f0ef13f1557e4e4aac4f20bae65817c1dd58b9686eb097bd510"
PID_PROBE_SCRIPT_HASH = (
    "5dc7a89436ef0953e990e35c50b83d4d4283e9e97d00a1fd9d47d3c9b01e5274"
)
SCOPE = "Single-request static-cache text model API latency; no service, GPU-only, or formal performance qualification"
ORDER = ("baseline", "candidate", "candidate", "baseline")
GPU_FIELDS = ("index", "uuid", "pci.bus_id", "memory.used", "utilization.gpu")
TELEMETRY_FIELDS = (
    "temperature.gpu",
    "clocks.current.sm",
    "clocks.current.memory",
    "power.draw",
    "power.limit",
)
DEVICE_SCOPE = "Boundary observations only, no reservation or continuous exclusivity proof; no query inside measured intervals"
FIELDS = {
    "schema_version",
    "comparison",
    "output_root",
    "environment_lock",
    "environment_lock_sha256",
    "model",
    "artifacts",
    "runtime",
    "protocol",
    "calibration",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def exact(value, keys, where):
    require(
        isinstance(value, dict) and set(value) == set(keys), where + ": fields differ"
    )


def integer(value, lower, upper, name):
    require(type(value) is int and lower <= value <= upper, name + ": invalid integer")


def absolute(value, name):
    require(
        isinstance(value, str) and Path(value).is_absolute(),
        name + ": absolute path required",
    )


def sha_string(value, name):
    require(
        isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
        name + ": SHA256 required",
    )


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def write_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def validate(config):
    exact(config, FIELDS, "config")
    require(
        type(config["schema_version"]) is int and config["schema_version"] == 1,
        "schema_version must be integer 1",
    )
    require(config["comparison"] in {"aa", "ab"}, "comparison must be aa or ab")
    if config["comparison"] == "aa":
        require(
            config["calibration"] is None, "A/A must not consume an A/B calibration"
        )
    else:
        exact(config["calibration"], {"report", "sha256"}, "calibration")
        absolute(config["calibration"]["report"], "calibration.report")
        sha_string(config["calibration"]["sha256"], "calibration.sha256")
    for key in ("output_root", "environment_lock"):
        absolute(config[key], key)
    sha_string(config["environment_lock_sha256"], "environment_lock_sha256")
    model = config["model"]
    exact(model, {"kind", "root", "lock", "lock_sha256"}, "model")
    require(model["kind"] in {"checkpoint", "small_fixture"}, "model kind")
    for key in ("root", "lock"):
        absolute(model[key], "model." + key)
    sha_string(model["lock_sha256"], "model.lock_sha256")
    exact(config["artifacts"], {"baseline", "candidate"}, "artifacts")
    for name, item in config["artifacts"].items():
        exact(
            item,
            {
                "wheel",
                "wheel_sha256",
                "build_report",
                "build_report_sha256",
                "installed_root",
            },
            name,
        )
        for key in ("wheel", "build_report"):
            absolute(item[key], name + "." + key)
            sha_string(item[key + "_sha256"], name + "." + key + "_sha256")
        if item["installed_root"] is not None:
            absolute(item["installed_root"], name + ".installed_root")
    same = (
        config["artifacts"]["baseline"]["wheel_sha256"]
        == config["artifacts"]["candidate"]["wheel_sha256"]
    )
    require(
        same == (config["comparison"] == "aa"),
        "A/A requires identical wheels; A/B requires distinct wheels",
    )
    runtime = config["runtime"]
    exact(
        runtime,
        {
            "cuda_root",
            "nccl_library",
            "nccl_sha256",
            "visible_devices",
            "tensor_parallel_size",
            "pid_namespace",
        },
        "runtime",
    )
    for key in ("cuda_root", "nccl_library"):
        absolute(runtime[key], key)
    sha_string(runtime["nccl_sha256"], "nccl_sha256")
    pid_policy = runtime["pid_namespace"]
    exact(
        pid_policy,
        {
            "strategy",
            "namespace",
            "nvidia_smi_sha256",
            "probe_stdout",
            "probe_stdout_sha256",
            "probe_script_sha256",
        },
        "pid_namespace",
    )
    require(
        pid_policy["strategy"] == "direct_local_pid"
        and isinstance(pid_policy["namespace"], str)
        and re.fullmatch(r"pid:\[[0-9]+\]", pid_policy["namespace"]) is not None,
        "only probe-certified direct_local_pid namespace mapping is supported",
    )
    absolute(pid_policy["probe_stdout"], "pid_namespace.probe_stdout")
    for key in ("nvidia_smi_sha256", "probe_stdout_sha256", "probe_script_sha256"):
        sha_string(pid_policy[key], "pid_namespace." + key)
    require(
        pid_policy["probe_script_sha256"] == PID_PROBE_SCRIPT_HASH,
        "unreviewed PID metrology source",
    )
    integer(runtime["tensor_parallel_size"], 1, 2, "tensor_parallel_size")
    devices = runtime["visible_devices"]
    require(
        isinstance(devices, str)
        and re.fullmatch(r"[0-9]+(?:,[0-9]+)*", devices) is not None,
        "visible_devices must be explicit physical ordinals",
    )
    require(
        len(devices.split(","))
        == len(set(devices.split(",")))
        == runtime["tensor_parallel_size"],
        "visible devices differ from TP",
    )
    p = config["protocol"]
    exact(
        p,
        {
            "blocks",
            "requests_per_process",
            "warmup_requests",
            "prompt_token_ids",
            "batch_size",
            "decode_tokens",
            "max_cache_len",
            "graph",
            "attention_backend",
        },
        "protocol",
    )
    for name, lo, hi in [
        ("blocks", 1, 1000),
        ("requests_per_process", 1, 1000),
        ("batch_size", 1, 8),
        ("warmup_requests", 1, 100),
        ("decode_tokens", 1, 8192),
        ("max_cache_len", 2, 32768),
    ]:
        integer(p[name], lo, hi, name)
    tokens = p["prompt_token_ids"]
    require(
        isinstance(tokens, list)
        and tokens
        and all(type(v) is int and 0 <= v < 2**31 for v in tokens),
        "nonempty explicit integer prompt token IDs required",
    )
    require(
        len(tokens) + p["decode_tokens"] <= p["max_cache_len"],
        "request exceeds cache capacity",
    )
    require(type(p["graph"]) is bool, "graph must be boolean")
    require(
        p["attention_backend"] == "default",
        "initial protocol is static-cache default attention only",
    )
    return config


def schedule(config):
    return [
        {
            "block": b,
            "position": i,
            "label": label,
            "run_id": f"block-{b:03d}-{i}-{label}",
        }
        for b in range(config["protocol"]["blocks"])
        for i, label in enumerate(ORDER)
    ]


def protocol_fingerprint(config):
    # A/A and A/B use exactly this protocol; changing samples after A/A changes it.
    frozen = {
        "protocol": config["protocol"],
        "runtime": config["runtime"],
        "model_lock_sha256": config["model"]["lock_sha256"],
        "environment_lock_sha256": config["environment_lock_sha256"],
        "runner_sha256": sha256_file(Path(__file__)),
    }
    return hashlib.sha256(canonical(frozen)).hexdigest()


def verify_inputs(config):
    for path, expected in [
        (config["model"]["lock"], config["model"]["lock_sha256"]),
        (config["environment_lock"], config["environment_lock_sha256"]),
        (config["runtime"]["nccl_library"], config["runtime"]["nccl_sha256"]),
    ]:
        require(
            sha256_file(_no_symlink(path)) == expected,
            "input identity changed: " + path,
        )
    model_lock = json.loads(Path(config["model"]["lock"]).read_text())
    actual = tree_manifest(config["model"]["root"])
    if config["model"]["kind"] == "small_fixture":
        require(
            Path(config["model"]["lock"]).resolve()
            == Path(config["model"]["root"]).resolve() / "fixture.lock.json",
            "small fixture lock must be its fixture.lock.json",
        )
        actual.pop("fixture.lock.json", None)
    else:
        require(
            Path(model_lock["model_root"]).resolve()
            == Path(config["model"]["root"]).resolve(),
            "model lock root differs",
        )
    require(
        actual == model_lock["files"]
        and manifest_digest(actual) == model_lock["manifest_sha256"],
        "checkpoint tree changed",
    )
    raw_config = json.loads((Path(config["model"]["root"]) / "config.json").read_text())
    fixture_schema = None
    if config["model"]["kind"] == "small_fixture":
        fixture_schema = json.loads(
            (Path(config["model"]["root"]) / "fixture-schema.json").read_text()
        )
    validate_model_domain(raw_config, config["protocol"], fixture_schema)
    environment = json.loads(Path(config["environment_lock"]).read_text())
    env_files = tree_manifest(environment["site"])
    require(
        env_files == environment["files"]
        and manifest_digest(env_files) == environment["manifest_sha256"],
        "environment tree changed",
    )
    require(
        sha256_file(environment["python"]) == environment["python_sha256"],
        "Python executable changed",
    )
    verify_pid_evidence(config["runtime"], environment["python"])
    for a in config["artifacts"].values():
        require(
            sha256_file(a["wheel"]) == a["wheel_sha256"]
            and sha256_file(a["build_report"]) == a["build_report_sha256"],
            "artifact identity changed",
        )
        build = json.loads(Path(a["build_report"]).read_text())
        require(
            build.get("lm_built") is True
            and build.get("wheel", {}).get("wheel_sha256") == a["wheel_sha256"],
            "wheel lacks matching successful LM build provenance",
        )
    verify_calibration(config)
    return environment, {
        "model_manifest": manifest_digest(actual),
        "environment_manifest": manifest_digest(env_files),
        "python_sha256": environment["python_sha256"],
    }


def validate_model_domain(model, protocol, fixture=None):
    require(
        model.get("model_type") in {"qwen3", "qwen2", "llama", "mistral", "gpt2"}
        and "text_config" not in model,
        "unsupported model/state/media protocol",
    )
    maximum = model.get("max_position_embeddings", model.get("n_positions"))
    require(
        type(maximum) is int and maximum > 0,
        "model positional capacity must be explicit",
    )
    require(
        len(protocol["prompt_token_ids"]) + protocol["decode_tokens"] <= maximum,
        "request exceeds frozen model positional capacity; larger KV cache does not extend the model",
    )
    require(
        type(model.get("vocab_size")) is int
        and all(t < model["vocab_size"] for t in protocol["prompt_token_ids"]),
        "prompt token out of vocabulary",
    )
    if fixture is not None:
        policy = fixture.get("execution", {})
        require(
            policy.get("cache") == "static"
            and policy.get("attention_backend") == "default"
            and policy.get("mamba_state_indices") is False
            and policy.get("full_logits") is True
            and policy.get("media") == "none_text_only"
            and policy.get("kv_cache_dtype") is None,
            "fixture needs a different cache/attention/state/media protocol; no implicit conversion",
        )


def verify_calibration(config):
    if config["comparison"] == "aa":
        return
    reference = config["calibration"]
    require(
        sha256_file(_no_symlink(reference["report"])) == reference["sha256"],
        "A/A report identity changed",
    )
    prior = json.loads(Path(reference["report"]).read_text())
    require(
        prior.get("status") == "OBSERVATIONS_RECORDED"
        and prior.get("comparison") == "aa",
        "completed A/A observations required before A/B",
    )
    require(
        prior.get("protocol_fingerprint") == protocol_fingerprint(config),
        "A/A protocol differs; freeze before A/B",
    )
    baseline = config["artifacts"]["baseline"]["wheel_sha256"]
    require(
        prior.get("artifact_wheel_sha256")
        == {"baseline": baseline, "candidate": baseline},
        "A/A used a different baseline",
    )
    require(
        prior.get("data_exclusion_count") == 0
        and prior.get("correctness_equal") is True,
        "A/A missing complete correct raw observations",
    )
    require(
        prior.get("schedule") == schedule(config)
        and len(prior.get("runs", [])) == len(schedule(config)),
        "A/A run set incomplete",
    )
    require(
        len(prior.get("device_observations", [])) == len(schedule(config)),
        "A/A idle observation set incomplete",
    )
    for admission, entry in zip(prior["device_observations"], schedule(config)):
        check_idle_admission(admission, entry, prior.get("gpu_identity"))
    for result, entry in zip(prior["runs"], schedule(config)):
        require(result.get("exit") == 0, "A/A worker failed")
        require(
            result.get("pid") == result.get("result", {}).get("worker_pid")
            and result.get("result", {}).get("gpu_identity")
            == prior.get("gpu_identity"),
            "A/A worker/device identity differs",
        )
        check_worker_report(
            result.get("result", {}),
            config["protocol"],
            entry,
            protocol_fingerprint(config),
            config["runtime"],
        )
    require(
        isinstance(prior.get("gpu_identity"), dict) and prior["gpu_identity"],
        "A/A lacks physical device identity",
    )
    return prior["gpu_identity"]


def parse_process_identity(status, namespace_link, local_pid):
    """Kernel-reported PID chain, not an automatic NVML PID allowlist."""
    fields = {}
    for line in status.splitlines():
        key, separator, value = line.partition(":")
        if separator and key in {"Pid", "Tgid", "NSpid"}:
            require(key not in fields, "duplicate proc PID identity field")
            parts = value.split()
            require(
                parts and all(v.isdecimal() and int(v) > 0 for v in parts),
                "unknown proc PID identity",
            )
            fields[key] = [int(v) for v in parts]
    require(
        set(fields) == {"Pid", "Tgid", "NSpid"}
        and len(fields["Pid"]) == len(fields["Tgid"]) == 1,
        "incomplete proc PID namespace identity",
    )
    require(
        type(local_pid) is int
        and local_pid > 0
        and fields["NSpid"][-1] == local_pid
        and fields["NSpid"][0] == fields["Pid"][0] == fields["Tgid"][0],
        "proc PID namespace chain differs from the worker process",
    )
    require(
        re.fullmatch(r"pid:\[[0-9]+\]", namespace_link) is not None,
        "unknown PID namespace handle",
    )
    return {
        "local_pid": local_pid,
        "procfs_pid": fields["Pid"][0],
        "namespace_pids": fields["NSpid"],
        "pid_namespace": namespace_link,
        "nvml_mapping": "UNRESOLVED",
    }


def validate_pid_evidence(evidence, policy, python):
    exact(
        evidence,
        {"pid", "pid_namespace", "status", "compute_processes"},
        "PID metrology evidence",
    )
    exact(evidence["status"], {"Pid:", "Tgid:", "NSpid:"}, "PID metrology proc status")
    identity = parse_process_identity(
        "\n".join(evidence["status"].values()),
        evidence["pid_namespace"],
        evidence["pid"],
    )
    rows = [
        [v.strip() for v in row]
        for row in csv.reader(evidence["compute_processes"].splitlines())
        if row
    ]
    require(
        len(rows) == 1
        and len(rows[0]) == 3
        and rows[0][0].startswith("GPU-")
        and rows[0][1].isdecimal()
        and int(rows[0][1]) == evidence["pid"]
        and rows[0][2] == python,
        "PID metrology does not prove direct_local_pid for the locked model Python",
    )
    require(
        identity["pid_namespace"] == policy["namespace"]
        and policy["strategy"] == "direct_local_pid",
        "PID metrology namespace/strategy differs",
    )
    return {
        **identity,
        "nvml_mapping": "direct_local_pid",
        "observed_gpu_uuid": rows[0][0],
    }


def verify_pid_evidence(runtime, python):
    policy = runtime["pid_namespace"]
    require(
        sha256_file(_no_symlink(policy["probe_stdout"]))
        == policy["probe_stdout_sha256"],
        "PID metrology bytes changed",
    )
    require(
        sha256_file(Path("/usr/bin/nvidia-smi").resolve())
        == policy["nvidia_smi_sha256"],
        "nvidia-smi query executable changed",
    )
    evidence = json.loads(Path(policy["probe_stdout"]).read_text())
    return validate_pid_evidence(evidence, policy, python)


def verify_worker_namespace(identity, evidence):
    require(
        identity["pid_namespace"] == evidence["pid_namespace"]
        and len(identity["namespace_pids"]) == len(evidence["namespace_pids"]),
        "OWNER_NAMESPACE_UNRESOLVED: worker namespace differs from certified query mapping",
    )
    return {
        **identity,
        "nvml_mapping": "direct_local_pid",
        "allowed_nvml_pid": identity["local_pid"],
    }


def observe_devices(visible, expected_identity, allowed_pid, phase, observations):
    """Read-only selected-device admission; every command is outside timing."""
    idle = allowed_pid is None
    record = {
        "phase": phase,
        "idle_required": idle,
        "allowed_pid": allowed_pid,
        "scope": DEVICE_SCOPE,
        "commands": [],
        "status": "REJECTED",
    }
    observations.append(record)

    def query(fields, compute=False, optional=False):
        command = [
            "/usr/bin/nvidia-smi",
            "-i",
            visible,
            ("--query-compute-apps=" if compute else "--query-gpu=") + ",".join(fields),
            "--format=csv,noheader,nounits",
        ]
        item = {"argv": command, "started_unix_ns": time.time_ns()}
        record["commands"].append(item)
        try:
            result = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=15,
                check=False,
            )
            item.update(
                exit=result.returncode,
                stdout=result.stdout.decode(errors="replace"),
                stderr=result.stderr.decode(errors="replace"),
            )
            require(result.returncode == 0, "nvidia-smi query failed")
            return [
                [v.strip() for v in row]
                for row in csv.reader(item["stdout"].splitlines())
                if row
            ]
        except Exception as error:
            item["error"] = repr(error)
            if optional:
                return None
            raise
        finally:
            item["finished_unix_ns"] = time.time_ns()

    try:
        rows = query(GPU_FIELDS)
        selected = visible.split(",")
        require(
            len(rows) == len(selected)
            and all(len(row) == len(GPU_FIELDS) for row in rows),
            "device query missing/extra/malformed selected cards",
        )
        require({row[0] for row in rows} == set(selected), "device ordinal set differs")
        identities = {}
        for ordinal, uuid, bdf, memory, utilization in rows:
            require(
                uuid.startswith("GPU-")
                and len(uuid) > 4
                and re.fullmatch(
                    r"[0-9A-Fa-f]{4,8}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-7]", bdf
                )
                is not None,
                "unknown GPU UUID/BDF",
            )
            require(
                memory.isdecimal()
                and utilization.isdecimal()
                and int(utilization) <= 100,
                "unknown GPU memory/utilization",
            )
            identities[ordinal] = {"uuid": uuid, "pci_bus_id": bdf}
            if idle:
                require(
                    int(memory) <= 256 and int(utilization) == 0,
                    "selected GPU busy or residual memory exceeds idle threshold",
                )
        require(
            len({v["uuid"] for v in identities.values()}) == len(selected),
            "duplicate device UUID",
        )
        record["identity"] = identities
        require(
            expected_identity is None or identities == expected_identity,
            "selected GPU UUID/BDF identity drift",
        )
        apps = query(("gpu_uuid", "pid", "process_name"), compute=True)
        by_uuid = {v["uuid"]: set() for v in identities.values()}
        processes = []
        for row in apps:
            require(
                len(row) == 3 and row[1].isdecimal() and int(row[1]) > 0,
                "unknown compute process observation",
            )
            if row[0] in by_uuid:
                by_uuid[row[0]].add(int(row[1]))
                processes.append(
                    {"uuid": row[0], "pid": int(row[1]), "process_name": row[2]}
                )
        record["selected_compute_processes"] = processes
        wanted = set() if idle else {allowed_pid}
        require(
            all(pids == wanted for pids in by_uuid.values()),
            "selected GPU has foreign compute PID or required worker ownership is unobserved",
        )
        telemetry = query(("index", *TELEMETRY_FIELDS), optional=True)
        record["telemetry"] = {
            "status": "UNAVAILABLE",
            "reason": "driver query unsupported or failed",
        }
        if telemetry is not None:
            if (
                len(telemetry) == len(selected)
                and {r[0] for r in telemetry if r} == set(selected)
                and all(len(r) == 6 for r in telemetry)
            ):
                values, complete = {}, True
                for row in telemetry:
                    values[row[0]] = {}
                    for field, raw in zip(TELEMETRY_FIELDS, row[1:]):
                        try:
                            number = float(raw)
                            require(
                                math.isfinite(number) and number >= 0,
                                "invalid telemetry value",
                            )
                            values[row[0]][field] = {"available": True, "value": number}
                        except ValueError:
                            complete = False
                            values[row[0]][field] = {"available": False, "raw": raw}
                record["telemetry"] = {
                    "status": "AVAILABLE" if complete else "PARTIAL",
                    "devices": values,
                }
            else:
                record["telemetry"] = {
                    "status": "UNAVAILABLE",
                    "reason": "malformed/partial driver telemetry rows",
                    "rows": telemetry,
                }
        record["status"] = "OBSERVED"
        return identities
    except BaseException as error:
        record["error"] = repr(error)
        raise


def idle_devices(visible, expected_identity, observations):
    identity = expected_identity
    # Let the previous exited worker's utilization sampling interval expire.
    # This is a fixed settling delay, not a retry-until-idle policy.
    time.sleep(2)
    for index in range(2):
        identity = observe_devices(
            visible, identity, None, f"pre_worker_idle_{index}", observations
        )
        if index == 0:
            time.sleep(2)
    return identity


def check_idle_admission(admission, entry, identity):
    records = admission.get("observations", [])
    require(
        admission.get("run_id") == entry["run_id"]
        and len(records) == 2
        and [r.get("phase") for r in records]
        == ["pre_worker_idle_0", "pre_worker_idle_1"],
        "worker lacks two scoped idle observations",
    )
    require(
        identity
        and all(
            r.get("status") == "OBSERVED"
            and r.get("idle_required") is True
            and r.get("allowed_pid") is None
            and r.get("identity") == identity
            and r.get("selected_compute_processes") == []
            for r in records
        ),
        "worker idle admission contains foreign/unknown identity",
    )


def extract_wheel(artifact, output):
    installed = artifact["installed_root"] is not None
    if installed:
        output = _no_symlink(artifact["installed_root"]).resolve()
        require(output.is_dir(), "installed wheel root missing")
    else:
        output.mkdir(exist_ok=False)
    files = {}
    with zipfile.ZipFile(artifact["wheel"]) as archive:
        for entry in archive.infolist():
            relative = _safe_relative(entry.filename.rstrip("/")).as_posix()
            require(relative not in files, "duplicate wheel member")
            require(
                (entry.external_attr >> 16) & 0o170000 != 0o120000,
                "wheel symlink forbidden",
            )
            if entry.is_dir():
                continue
            data = archive.read(entry)
            files[relative] = hashlib.sha256(data).hexdigest()
            if not installed:
                target = output / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as stream:
                    stream.write(data)
    require(
        files.get("infinilm/infer_engine.py") == LM_API_HASH,
        "wheel public LM API differs from fixed revision",
    )
    native = {n: h for n, h in files.items() if n.endswith(".so")}
    require(
        all(
            "infinilm/_lib/" + n in native
            for n in ("libinfiniops.so", "libinfinirt.so", "libinfiniccl.so")
        ),
        "wheel runtime incomplete",
    )
    frozen = json.loads(Path(artifact["build_report"]).read_text())["wheel"][
        "native_files"
    ]
    require(native == frozen, "wheel native files differ from build provenance")
    record = {
        "files": files,
        "native_files": native,
        "manifest_sha256": manifest_digest(files),
        "root": str(output),
        "pip_installed": installed,
    }
    verify_wheel_tree(output, record)
    return record


def verify_wheel_tree(root, manifest):
    root = Path(root)
    if not manifest["pip_installed"]:
        require(tree_manifest(root) == manifest["files"], "extracted wheel changed")
        return
    # pip replaces RECORD and adds installer metadata. All original executable
    # Python/native bytes remain checked; other modules inside our package fail.
    for name, digest in manifest["files"].items():
        if name.endswith(".dist-info/RECORD"):
            continue
        require(
            sha256_file(_no_symlink(root / name)) == digest,
            "installed wheel byte mismatch: " + name,
        )
    actual = tree_manifest(root / "infinilm")
    actual = {
        "infinilm/" + n: h
        for n, h in actual.items()
        if "__pycache__" not in Path(n).parts
    }
    expected = {n: h for n, h in manifest["files"].items() if n.startswith("infinilm/")}
    require(actual == expected, "installed infinilm package has unexpected files")


def timed_request(
    engine, prompt, metadata, synchronize, clock=time.perf_counter_ns, batch_size=1
):
    """No readback/check/log/per-token runner sync in this measured function."""
    synchronize()
    start = clock()
    result = engine.forward_raw(input_ids=prompt, **metadata[0])
    outputs, reports = [result["output_ids"]], [result["execution_report"]]
    synchronize()
    split = clock()
    for arguments in metadata[1:]:
        result = engine.forward_raw(
            input_ids=outputs[-1].view([batch_size, 1]), **arguments
        )
        outputs.append(result["output_ids"])
        reports.append(result["execution_report"])
    synchronize()
    end = clock()
    return (
        {
            "prefill_ns": split - start,
            "decode_ns": end - split,
            "request_ns": end - start,
        },
        outputs,
        reports,
    )


def request_inputs(core, protocol):
    """Fresh public CPU inputs per request; no reduced-batch fallback."""
    batch = protocol["batch_size"]
    prompt = core.from_list(
        [list(protocol["prompt_token_ids"]) for _ in range(batch)], dtype=core.int64
    )
    metadata = []
    past = 0
    for index in range(protocol["decode_tokens"] + 1):
        count = len(protocol["prompt_token_ids"]) if index == 0 else 1
        metadata.append(
            dict(
                position_ids=core.from_list(
                    [list(range(past, past + count)) for _ in range(batch)],
                    dtype=core.int64,
                ),
                past_kv_lengths=core.from_list([past] * batch, dtype=core.int32),
                total_kv_lengths=core.from_list(
                    [past + count] * batch, dtype=core.int32
                ),
                input_offsets=core.from_list(
                    [i * count for i in range(batch + 1)], dtype=core.int32
                ),
                cu_seqlens=core.from_list(
                    [i * (past + count) for i in range(batch + 1)], dtype=core.int32
                ),
                sample_all_positions=False,
                temperature=0.0,
                top_k=1,
                top_p=1.0,
            )
        )
        past += count
    return prompt, metadata


def graph_records(reports, enabled):
    records = [dict(r) for r in reports]
    require(len(records) >= 2, "missing decode graph telemetry")
    if enabled:
        require(
            all(
                r.get("mode") in {"device_graph", "mixed_graph"}
                and type(r.get("device_graph_segments")) is int
                and r["device_graph_segments"] > 0
                for r in records[1:]
            ),
            "requested Graph has no observed hardware segments for every decode",
        )
    else:
        require(
            all(r.get("mode") == "eager" for r in records),
            "eager request observed another execution mode",
        )
    return records


def check_worker_report(result, protocol, entry, fingerprint, runtime=None):
    require(
        result.get("status") == "OBSERVATIONS_RECORDED"
        and result.get("entry") == entry,
        "worker status/entry differs",
    )
    require(result.get("protocol_fingerprint") == fingerprint, "worker protocol drift")
    require(
        type(result.get("worker_pid")) is int and result["worker_pid"] > 0,
        "missing worker PID",
    )
    process_identity = result.get("process_identity", {})
    proof = result.get("pid_namespace_proof", {})
    require(
        process_identity.get("local_pid") == result["worker_pid"]
        and process_identity.get("allowed_nvml_pid") == result["worker_pid"]
        and process_identity.get("nvml_mapping")
        == proof.get("strategy")
        == "direct_local_pid"
        and process_identity.get("pid_namespace") == proof.get("namespace"),
        "unresolved worker PID namespace mapping",
    )
    if runtime is not None:
        require(
            proof == runtime["pid_namespace"],
            "worker PID mapping proof differs from frozen runtime",
        )
    require(
        result.get("process_identity_after") == process_identity,
        "worker final PID namespace evidence differs",
    )
    observations = result.get("device_observations", [])
    require(
        len(observations) == 2
        and [r.get("phase") for r in observations] == ["loaded", "finished"],
        "missing loaded/finished device ownership observations",
    )
    require(
        all(
            r.get("status") == "OBSERVED"
            and r.get("idle_required") is False
            and r.get("allowed_pid") == result["worker_pid"]
            and r.get("identity") == result.get("gpu_identity")
            for r in observations
        )
        and result.get("gpu_identity"),
        "invalid worker device ownership scope",
    )
    for metric in ("engine_prepare_ns", "load_finalize_initial_graph_ns"):
        require(
            type(result.get(metric)) is int and result[metric] > 0,
            "invalid setup latency",
        )
    expected = (
        [("first", 0)]
        + [("warmup", n) for n in range(protocol["warmup_requests"])]
        + [("stable_reset_request", n) for n in range(protocol["requests_per_process"])]
    )
    require(
        [(s.get("phase"), s.get("index")) for s in result.get("samples", [])]
        == expected,
        "first/warmup/stable sample set differs",
    )
    correctness = result.get("correctness", {})
    expected_steps = protocol["decode_tokens"] + 1
    require(
        correctness.get("full_logits_checked_outside_timing") is True
        and correctness.get("greedy") is True,
        "missing independent correctness validation",
    )
    require(
        len(correctness.get("token_ids", [])) == expected_steps
        and len(correctness.get("per_step_float32_logits_sha256", []))
        == expected_steps,
        "validation trace length",
    )
    for digest in correctness["per_step_float32_logits_sha256"]:
        sha_string(digest, "logits digest")
    for sample in result["samples"]:
        for name in ("prefill_ns", "decode_ns", "request_ns"):
            require(
                type(sample.get(name)) is int and sample[name] > 0,
                "invalid raw latency",
            )
        require(
            sample["request_ns"] == sample["prefill_ns"] + sample["decode_ns"],
            "phase timing does not cover request",
        )
        require(
            sample.get("token_ids") == correctness["token_ids"],
            "timed tokens differ from validation",
        )
        require(
            all(
                isinstance(row, list)
                and len(row) == protocol["batch_size"]
                and all(type(t) is int and t >= 0 for t in row)
                for row in sample["token_ids"]
            ),
            "token batch shape",
        )
        require(
            len(sample.get("execution_reports", [])) == expected_steps,
            "graph trace length",
        )
        graph_records(sample["execution_reports"], protocol["graph"])
        require(
            type(sample.get("reset_and_recompile_ns")) is int
            and (
                sample["reset_and_recompile_ns"] == 0
                if sample["phase"] == "first"
                else sample["reset_and_recompile_ns"] > 0
            ),
            "invalid reset/recompile latency",
        )


def block_ratios(group):
    require(
        len(group) == 4 and [r["label"] for r in group] == list(ORDER),
        "incomplete ABBA block",
    )
    values = {label: {} for label in ("baseline", "candidate")}
    for item in group:
        target, result = values[item["label"]], item["result"]
        for metric in ("engine_prepare_ns", "load_finalize_initial_graph_ns"):
            target.setdefault(metric, []).append(result[metric])
        for sample in result["samples"]:
            # Warmup stays in raw evidence but is not a stable/cold estimator.
            if sample["phase"] not in {"first", "stable_reset_request"}:
                continue
            for metric in (
                "prefill_ns",
                "decode_ns",
                "request_ns",
                "reset_and_recompile_ns",
            ):
                if sample["phase"] == "first" and metric == "reset_and_recompile_ns":
                    continue
                target.setdefault(sample["phase"] + "." + metric, []).append(
                    sample[metric]
                )
    require(
        set(values["baseline"]) == set(values["candidate"]), "paired metric set differs"
    )
    ratios = {}
    for metric in values["baseline"]:
        baseline, candidate = values["baseline"][metric], values["candidate"][metric]
        require(
            len(baseline) == len(candidate)
            and all(type(v) is int and v > 0 for v in baseline + candidate),
            "invalid paired raw values",
        )
        ratios[metric] = math.exp(
            statistics.mean(map(math.log, candidate))
            - statistics.mean(map(math.log, baseline))
        )
    return {"block": group[0]["block"], "candidate_over_baseline": ratios}


def loaded_identity(wheel_root, native):
    require(
        Path("/proc/self/maps").is_file(),
        "actual loaded-library audit requires Linux /proc",
    )
    paths = sorted(
        {
            line.split(None, 5)[-1].strip()
            for line in Path("/proc/self/maps").read_text().splitlines()
            if len(line.split(None, 5)) == 6 and line.split(None, 5)[-1].startswith("/")
        }
    )
    project = {}
    for relative, digest in native.items():
        expected = (wheel_root / relative).resolve()
        actual = [Path(p).resolve() for p in paths if Path(p).name == expected.name]
        require(
            actual == [expected] and sha256_file(expected) == digest,
            "unexpected loaded project library: " + relative,
        )
        project[relative] = {"path": str(expected), "sha256": digest}
    system = {
        p: sha256_file(Path(p).resolve())
        for p in paths
        if Path(p).is_file() and (".so" in Path(p).name or p.endswith("/python3"))
    }
    runtime = {}
    for path, digest in system.items():
        name = Path(path).name
        if name.startswith(
            ("libcuda", "libcublas", "libnccl", "libstdc++", "libgcc_s", "libc.so")
        ):
            require(name not in runtime, "multiple loaded runtime copies: " + name)
            runtime[name] = digest
    return {
        "project": project,
        "mapped_elf_files": system,
        "system_runtime_identity": runtime,
    }


def worker(job):
    config, entry = job["config"], job["entry"]
    validate(config)
    output = Path(job["output"])
    report = {
        "status": "FAILED",
        "performance_qualified": False,
        "entry": entry,
        "samples": [],
        "scope": SCOPE,
        "worker_pid": os.getpid(),
        "gpu_identity": job["gpu_identity"],
        "device_observations": [],
        "device_observation_scope": DEVICE_SCOPE,
    }
    try:
        print(
            "BENCH_PROGRESS="
            + json.dumps({"run_id": entry["run_id"], "stage": "worker_started"}),
            flush=True,
        )
        wheel_root = Path(job["wheel_root"])
        manifest = job["wheel_manifest"]
        verify_wheel_tree(wheel_root, manifest)
        require(
            sha256_file(config["environment_lock"])
            == config["environment_lock_sha256"],
            "worker environment lock changed",
        )
        environment = json.loads(Path(config["environment_lock"]).read_text())
        require(
            Path(sys.executable).resolve() == Path(environment["python"]).resolve(),
            "worker Python differs from PID metrology runtime",
        )
        certified = verify_pid_evidence(config["runtime"], environment["python"])
        process_identity = parse_process_identity(
            Path("/proc/self/status").read_text(),
            os.readlink("/proc/self/ns/pid"),
            os.getpid(),
        )
        report["process_identity"] = process_identity
        report["pid_namespace_proof"] = config["runtime"]["pid_namespace"]
        process_identity = verify_worker_namespace(process_identity, certified)
        report["process_identity"] = process_identity
        sys.path.insert(0, str(wheel_root))
        import numpy as np
        from infinilm import _core as core
        from infinilm.cache.cache import StaticKVCacheConfig
        from infinilm.distributed import DistConfig
        from infinilm.infer_engine import (
            InferEngine,
            read_hf_config,
            model_uses_mamba_cache,
        )
        from infinilm.modeling_utils import load_model_state_dict_by_file

        p, runtime = config["protocol"], config["runtime"]
        model_root = config["model"]["root"]
        model_config = read_hf_config(model_root)
        require(
            model_config.get("model_type")
            in {"qwen3", "qwen2", "llama", "mistral", "gpt2"}
            and not model_uses_mamba_cache(model_config)
            and "text_config" not in model_config,
            "model needs an unimplemented state/media protocol; no fallback",
        )
        require(
            all(t < model_config["vocab_size"] for t in p["prompt_token_ids"]),
            "prompt token out of vocabulary",
        )

        def cache():
            return StaticKVCacheConfig(
                max_batch_size=p["batch_size"], max_cache_len=p["max_cache_len"]
            )

        def sync():
            for rank in range(runtime["tensor_parallel_size"]):
                core.set_device(core.device("cuda", rank))
                core.sync_device()
            core.set_device(core.device("cuda", 0))

        core.set_device(core.device("cuda", 0))
        print(
            "BENCH_PROGRESS="
            + json.dumps({"run_id": entry["run_id"], "stage": "engine_prepare_begin"}),
            flush=True,
        )
        start = time.perf_counter_ns()
        engine = InferEngine(
            model_path=model_root,
            device=core.device("cuda", 0),
            distributed_config=DistConfig(runtime["tensor_parallel_size"]),
            cache_config=cache(),
            enable_graph_compiling=p["graph"],
            attention_backend=p["attention_backend"],
            weight_load_mode="sync",
            pre_transpose=False,
        )
        sync()
        report["engine_prepare_ns"] = time.perf_counter_ns() - start
        print(
            "BENCH_PROGRESS="
            + json.dumps(
                {
                    "run_id": entry["run_id"],
                    "stage": "weight_load_begin",
                    "model": model_root,
                }
            ),
            flush=True,
        )
        start = time.perf_counter_ns()
        load_model_state_dict_by_file(engine, model_root, dtype=engine.dtype)
        sync()
        report["load_finalize_initial_graph_ns"] = time.perf_counter_ns() - start
        print(
            "BENCH_PROGRESS="
            + json.dumps({"run_id": entry["run_id"], "stage": "weight_load_complete"}),
            flush=True,
        )
        report["loaded_before"] = loaded_identity(wheel_root, manifest["native_files"])
        observe_devices(
            runtime["visible_devices"],
            job["gpu_identity"],
            process_identity["allowed_nvml_pid"],
            "loaded",
            report["device_observations"],
        )

        def reset():
            sync()
            start = time.perf_counter_ns()
            # Public reset also recompiles workers in the fixed native engine.
            engine.reset_cache(cache())
            sync()
            return time.perf_counter_ns() - start

        phases = (
            [("first", 0)]
            + [("warmup", n) for n in range(p["warmup_requests"])]
            + [("stable_reset_request", n) for n in range(p["requests_per_process"])]
        )
        for phase, index in phases:
            reset_ns = 0 if phase == "first" else reset()
            prompt, metadata = request_inputs(core, p)
            durations, ids, graphs = timed_request(
                engine, prompt, metadata, sync, batch_size=p["batch_size"]
            )
            # Everything below is outside both measured intervals.
            require(
                all(type(n) is int and n > 0 for n in durations.values()),
                "nonpositive timing",
            )
            require(
                len({t.data_ptr() for t in ids}) == len(ids),
                "borrowed token output storage was reused; trace cannot be validated",
            )
            tokens = [t.to_numpy().reshape(-1).tolist() for t in ids]
            require(
                all(len(row) == p["batch_size"] for row in tokens),
                "output batch changed",
            )
            require(
                prompt.to_numpy().tolist()
                == [p["prompt_token_ids"] for _ in range(p["batch_size"])],
                "request input changed",
            )
            sample = {
                "phase": phase,
                "index": index,
                **durations,
                "reset_and_recompile_ns": reset_ns,
                "token_ids": tokens,
                "execution_reports": [dict(r) for r in graphs],
            }
            report["samples"].append(sample)
            graph_records(graphs, p["graph"])
            print(
                "BENCH_PROGRESS="
                + json.dumps(
                    {
                        "run_id": entry["run_id"],
                        "stage": "request_recorded",
                        "phase": phase,
                        "index": index,
                    }
                ),
                flush=True,
            )
            del prompt, metadata, ids, graphs

        # Separate correctness pass, including per-step full logits; no timing.
        report["validation_reset_ns"] = reset()
        prompt, metadata = request_inputs(core, p)
        current, tokens, logits_hashes = prompt, [], []
        for index, arguments in enumerate(metadata):
            result = engine.forward_raw(input_ids=current, **arguments)
            sync()
            chosen = result["output_ids"].to_numpy().reshape(-1).tolist()
            require(len(chosen) == p["batch_size"], "validation batch changed")
            tensor = result["logits"]
            if tensor.dtype == core.bfloat16:
                cpu = tensor.to(core.device("cpu")).contiguous()
                bits = np.empty(cpu.shape, dtype=np.uint16)
                ctypes.memmove(bits.ctypes.data, cpu.data_ptr(), bits.nbytes)
                logits = (bits.astype(np.uint32) << 16).view(np.float32)
            else:
                logits = tensor.to_numpy().astype(np.float32)
            logits = logits.reshape(-1, logits.shape[-1])
            count = len(p["prompt_token_ids"]) if index == 0 else 1
            require(
                logits.shape[0] in {p["batch_size"], p["batch_size"] * count},
                "unexpected logits position layout",
            )
            if logits.shape[0] != p["batch_size"]:
                logits = logits[[count * (i + 1) - 1 for i in range(p["batch_size"])]]
            logits = logits.copy()
            require(
                bool(np.isfinite(logits).all())
                and chosen == np.argmax(logits, axis=-1).tolist(),
                "nonfinite/non-greedy validation output",
            )
            tokens.append(chosen)
            logits_hashes.append(hashlib.sha256(logits.tobytes()).hexdigest())
            current = core.from_list([[token] for token in chosen], dtype=core.int64)
        require(
            all(s["token_ids"] == tokens for s in report["samples"]),
            "timed request differs from independent validation trace",
        )
        report["correctness"] = {
            "token_ids": tokens,
            "per_step_float32_logits_sha256": logits_hashes,
            "full_logits_checked_outside_timing": True,
            "greedy": True,
        }
        np.save(output / "validation-final-logits.npy", logits, allow_pickle=False)
        report["validation_final_logits_sha256"] = sha256_file(
            output / "validation-final-logits.npy"
        )
        report["loaded_after"] = loaded_identity(wheel_root, manifest["native_files"])
        require(
            report["loaded_before"]["project"] == report["loaded_after"]["project"],
            "project libraries changed",
        )
        require(
            all(
                report["loaded_after"]["mapped_elf_files"].get(path) == digest
                for path, digest in report["loaded_before"]["mapped_elf_files"].items()
            ),
            "loaded ELF identity changed",
        )
        verify_wheel_tree(wheel_root, manifest)
        after_identity = verify_worker_namespace(
            parse_process_identity(
                Path("/proc/self/status").read_text(),
                os.readlink("/proc/self/ns/pid"),
                os.getpid(),
            ),
            certified,
        )
        report["process_identity_after"] = after_identity
        require(
            after_identity == process_identity,
            "worker PID namespace changed during execution",
        )
        observe_devices(
            runtime["visible_devices"],
            job["gpu_identity"],
            process_identity["allowed_nvml_pid"],
            "finished",
            report["device_observations"],
        )
        report.update(
            status="OBSERVATIONS_RECORDED",
            protocol_fingerprint=protocol_fingerprint(config),
            prompt_token_ids=p["prompt_token_ids"],
            decode_tokens=p["decode_tokens"],
            batch_size=p["batch_size"],
            graph_telemetry_scope="rank0 only; all-rank device completion synchronized at phase boundaries",
            intrinsic_lm_token_d2h_and_stream_sync=True,
            runner_decode_loop_syncs=0,
            host_uname=list(os.uname()),
            cpu_affinity=sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None,
        )
    except BaseException as error:
        report["error"] = repr(error)
        traceback.print_exc()
    write_new(output / "worker-report.json", report)
    return report


def run(config):
    validate(config)
    print('BENCH_PROGRESS={"stage":"immutable_input_guards_begin"}', flush=True)
    environment, before = verify_inputs(config)
    print('BENCH_PROGRESS={"stage":"immutable_input_guards_complete"}', flush=True)
    out = _no_symlink(config["output_root"]).resolve()
    inputs = [
        config["model"]["root"],
        environment["site"],
        *[a["wheel"] for a in config["artifacts"].values()],
        *[
            a["installed_root"]
            for a in config["artifacts"].values()
            if a["installed_root"] is not None
        ],
    ]
    for source in inputs:
        path = Path(source).resolve()
        require(
            out != path and out not in path.parents and path not in out.parents,
            "output overlaps immutable input",
        )
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "FAILED",
        "scope": SCOPE,
        "performance_qualified": False,
        "comparison": config["comparison"],
        "protocol_fingerprint": protocol_fingerprint(config),
        "schedule": schedule(config),
        "runs": [],
        "inputs_before": before,
        "artifact_wheel_sha256": {
            k: a["wheel_sha256"] for k, a in config["artifacts"].items()
        },
        "device_observations": [],
        "device_observation_scope": DEVICE_SCOPE,
    }
    write_new(out / "config.json", config)
    write_new(
        out / "frozen-protocol.json",
        {
            "fingerprint": report["protocol_fingerprint"],
            "protocol": config["protocol"],
            "schedule": report["schedule"],
        },
    )
    try:
        wheels = out / "wheels"
        wheels.mkdir()
        manifests = {
            label: extract_wheel(a, wheels / label)
            for label, a in config["artifacts"].items()
        }
        write_new(out / "wheel-manifests.json", manifests)
        runtime_dir = out / "external-runtime"
        runtime_dir.mkdir()
        shutil.copyfile(config["runtime"]["nccl_library"], runtime_dir / "libnccl.so.2")
        reference, reference_runtime = None, None
        gpu_identity = verify_calibration(config)
        for entry in report["schedule"]:
            path = out / entry["run_id"]
            path.mkdir()
            for name in ("home", "tmp"):
                (path / name).mkdir()
            admission = {"run_id": entry["run_id"], "observations": []}
            report["device_observations"].append(admission)
            gpu_identity = idle_devices(
                config["runtime"]["visible_devices"],
                gpu_identity,
                admission["observations"],
            )
            check_idle_admission(admission, entry, gpu_identity)
            report["gpu_identity"] = gpu_identity
            job = {
                "config": config,
                "entry": entry,
                "output": str(path),
                "wheel_root": manifests[entry["label"]]["root"],
                "wheel_manifest": manifests[entry["label"]],
                "gpu_identity": gpu_identity,
            }
            write_new(path / "job.json", job)
            env = {
                "PATH": "/usr/bin:/bin",
                "HOME": str(path / "home"),
                "TMPDIR": str(path / "tmp"),
                "LANG": "C.UTF-8",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONNOUSERSITE": "1",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "CUDA_VISIBLE_DEVICES": config["runtime"]["visible_devices"],
                "LD_LIBRARY_PATH": str(runtime_dir)
                + ":"
                + str(Path(config["runtime"]["cuda_root"]) / "lib64"),
            }
            argv = [
                environment["python"],
                "-I",
                "-B",
                "-X",
                "pycache_prefix=" + str(path / "empty-pycache"),
                str(Path(__file__).resolve()),
                "worker",
                str(path / "job.json"),
            ]
            print(
                "BENCH_PROGRESS=" + json.dumps({"stage": "process_start", **entry}),
                flush=True,
            )
            with (path / "process.log").open("xb") as log:
                process = subprocess.Popen(
                    argv,
                    cwd=path,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                )
                write_new(
                    path / "process-identity.json",
                    {"pid": process.pid, "argv": argv, "environment": env},
                )
                for line in process.stdout:
                    log.write(line)
                    if line.startswith(b"BENCH_PROGRESS="):
                        print(line.decode().rstrip(), flush=True)
                process.wait()
            item = {
                **entry,
                "argv": argv,
                "exit": process.returncode,
                "pid": process.pid,
                "log_sha256": sha256_file(path / "process.log"),
            }
            if (path / "worker-report.json").is_file():
                item["report_sha256"] = sha256_file(path / "worker-report.json")
                result = json.loads((path / "worker-report.json").read_text())
                item["result"] = result
            report["runs"].append(item)
            require(
                process.returncode == 0
                and item.get("result", {}).get("status") == "OBSERVATIONS_RECORDED",
                "isolated model process failed",
            )
            check_worker_report(
                result,
                config["protocol"],
                entry,
                report["protocol_fingerprint"],
                config["runtime"],
            )
            require(
                result["worker_pid"] == process.pid
                and result["gpu_identity"] == gpu_identity,
                "worker PID/device identity differs from controller admission",
            )
            if reference is None:
                reference = result["correctness"]
                reference_runtime = result["loaded_after"]["system_runtime_identity"]
            require(
                result["correctness"] == reference,
                "paired model tokens or full-logit hashes differ; timings retained but unqualified",
            )
            require(
                result["loaded_after"]["system_runtime_identity"] == reference_runtime,
                "paired processes loaded different CUDA/system runtime bytes",
            )
        _, after = verify_inputs(config)
        require(before == after, "input guards changed")
        # Observational ratios only: no confidence/non-inferiority or PASS label.
        ratios = []
        for block in range(config["protocol"]["blocks"]):
            group = report["runs"][4 * block : 4 * block + 4]
            ratios.append(block_ratios(group))
        report.update(
            status="OBSERVATIONS_RECORDED",
            inputs_after=after,
            correctness_equal=True,
            raw_block_ratios=ratios,
            data_exclusion_count=0,
            warning="Collection and exact-trace agreement only; A/A calibration and formal non-regression assessment remain separate",
        )
    except BaseException as error:
        report["error"] = repr(error)
        traceback.print_exc()
        try:
            _, after = verify_inputs(config)
            report["inputs_after_failure"] = after
            report["input_guards_unchanged_after_failure"] = before == after
        except BaseException as guard_error:
            report["input_guard_failure"] = repr(guard_error)
    write_new(out / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("validate", "run", "worker"))
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.action == "validate":
        validate(config)
        print(
            json.dumps(
                {
                    "status": "SCHEMA_VALID_ONLY",
                    "protocol_fingerprint": protocol_fingerprint(config),
                    "processes": len(schedule(config)),
                }
            )
        )
        return 0
    result = worker(config) if args.action == "worker" else run(config)
    print(json.dumps({"status": result["status"], "performance_qualified": False}))
    return 0 if result["status"] == "OBSERVATIONS_RECORDED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
