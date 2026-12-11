#!/usr/bin/env python3
"""Replay a small greedy model case using an installed, unchanged LM wheel.

This is functional evidence for one pinned checkpoint and configuration, never a
performance measurement, full model-family qualification, or service soak test.
"""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import shutil
import sys
import traceback
import zipfile

VERIFICATION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VERIFICATION))
from conformance.baseline_build import _run  # noqa: E402
from conformance.sources import (  # noqa: E402
    _no_symlink,
    sha256_file,
    tree_manifest,
    manifest_digest,
    write_json_new,
)

FIELDS = {
    "label",
    "wheel",
    "wheel_sha256",
    "model_lock",
    "environment_lock",
    "output_root",
    "nccl_library",
    "nccl_sha256",
    "cuda_root",
    "visible_devices",
    "tensor_parallel_size",
    "graph",
    "prompt",
    "new_tokens",
    "max_cache_len",
}
SCOPE = "Representative checkpoint greedy prefill/decode; no performance or whole-SDK qualification"


def validate(config):
    if not isinstance(config, dict) or set(config) != FIELDS:
        raise ValueError("Model config fields differ from the documented API")
    if (
        config["label"] not in {"baseline", "candidate"}
        or type(config["graph"]) is not bool
    ):
        raise ValueError("Explicit baseline/candidate and boolean graph required")
    if type(config["tensor_parallel_size"]) is not int or config[
        "tensor_parallel_size"
    ] not in {1, 2}:
        raise ValueError("This bounded case supports TP1/TP2 only")
    devices = config["visible_devices"].split(",")
    if (
        len(devices) != config["tensor_parallel_size"]
        or len(set(devices)) != len(devices)
        or any(not d.isdigit() for d in devices)
    ):
        raise ValueError("Visible device count must equal tensor parallel size")
    if type(config["new_tokens"]) is not int or not 2 <= config["new_tokens"] <= 32:
        raise ValueError("Require 2..32 tokens, including at least one decode")
    if (
        type(config["max_cache_len"]) is not int
        or not 128 <= config["max_cache_len"] <= 1024
    ):
        raise ValueError("Require bounded static KV capacity 128..1024")
    if not isinstance(config["prompt"], str) or not config["prompt"]:
        raise ValueError("Nonempty fixed prompt required")
    for key in (
        "wheel",
        "model_lock",
        "environment_lock",
        "output_root",
        "nccl_library",
        "cuda_root",
    ):
        if not isinstance(config[key], str) or not Path(config[key]).is_absolute():
            raise ValueError(f"Absolute path required: {key}")
    return config


def verify_tree(lock, root):
    files = tree_manifest(root)
    if files != lock["files"] or manifest_digest(files) != lock["manifest_sha256"]:
        raise ValueError("Locked input tree changed: " + str(root))
    return {"manifest_sha256": manifest_digest(files), "file_count": len(files)}


def isolated_output(output, input_roots):
    output = _no_symlink(output).resolve()
    for root in input_roots:
        root = Path(root).resolve()
        if output == root or root in output.parents or output in root.parents:
            raise ValueError("Model output must not overlap a read-only input tree")
    return output


def classify_steps(steps, graph):
    if len(steps) < 2 or any(
        not s.get("logits_finite") or not s.get("greedy_matches_logits") for s in steps
    ):
        raise ValueError("Incomplete decode or nonfinite/non-greedy result")
    decode = [s["execution_report"] for s in steps[1:]]
    hardware_graph = all(
        r.get("mode") in {"device_graph", "mixed_graph"}
        and r.get("device_graph_segments", 0) > 0
        for r in decode
    )
    if graph and not hardware_graph:
        return "FUNCTIONAL_GRAPH_FALLBACK", False
    if not graph and any(s["execution_report"].get("mode") != "eager" for s in steps):
        raise ValueError("Ordinary execution unexpectedly used a graph")
    return "REPRESENTATIVE_FUNCTIONAL_COMPLETED", hardware_graph


def mapped_libraries(wheel_root, native_files,
                     external_prefixes=("libcuda", "libcublas", "libnccl")):
    mapped = sorted(
        set(
            line.split(None, 5)[-1].strip()
            for line in Path("/proc/self/maps").read_text().splitlines()
            if len(line.split(None, 5)) == 6 and line.split(None, 5)[-1].startswith("/")
        )
    )
    project = {}
    for relative, digest in native_files.items():
        expected = (wheel_root / relative).resolve()
        matches = [Path(p).resolve() for p in mapped if Path(p).name == expected.name]
        if matches != [expected] or sha256_file(expected) != digest:
            raise ValueError(
                "Project library not loaded from selected wheel: " + relative
            )
        project[relative] = str(expected)
    external = {
        p: sha256_file(Path(p).resolve())
        for p in mapped
        if Path(p).name.startswith(external_prefixes)
    }
    return {
        "project": project,
        "external_runtime_files": external,
        "mapped_files": mapped,
    }


def worker(config):
    # The unchanged wheel is the sole source of LM code, never a development tree.
    out = Path(config["output_root"])
    wheel_root = out / "wheel-extracted"
    sys.path.insert(0, str(wheel_root))
    import numpy as np
    from transformers import AutoTokenizer
    from infinilm import _core as core
    from infinilm.cache.cache import StaticKVCacheConfig
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import InferEngine
    from infinilm.modeling_utils import load_model_state_dict_by_file

    lock = json.loads(Path(config["model_lock"]).read_text())
    model = lock["model_root"]
    tokenizer = AutoTokenizer.from_pretrained(
        model, local_files_only=True, trust_remote_code=False
    )
    tokens = tokenizer.encode(config["prompt"], add_special_tokens=False)
    if not tokens or len(tokens) + config["new_tokens"] > config["max_cache_len"]:
        raise ValueError("Prompt exceeds the bounded static-cache case")
    core.set_device(core.device("cuda", 0))
    engine = InferEngine(
        model_path=model,
        device=core.device("cuda", 0),
        distributed_config=DistConfig(config["tensor_parallel_size"]),
        cache_config=StaticKVCacheConfig(
            max_batch_size=1, max_cache_len=config["max_cache_len"]
        ),
        enable_graph_compiling=config["graph"],
        attention_backend="default",
        weight_load_mode="sync",
        pre_transpose=False,
    )
    load_model_state_dict_by_file(engine, model, dtype=engine.dtype)
    print("MODEL_WEIGHTS_LOADED", flush=True)
    past, generated, steps = 0, [], []
    current = tokens
    for index in range(config["new_tokens"]):
        size = len(current)
        result = engine.forward_raw(
            input_ids=core.from_list([current], dtype=core.int64),
            position_ids=core.from_list(
                [list(range(past, past + size))], dtype=core.int64
            ),
            past_kv_lengths=core.from_list([past], dtype=core.int32),
            total_kv_lengths=core.from_list([past + size], dtype=core.int32),
            input_offsets=core.from_list([0, size], dtype=core.int32),
            cu_seqlens=core.from_list([0, past + size], dtype=core.int32),
            sample_all_positions=False,
            temperature=0.0,
            top_k=1,
            top_p=1.0,
        )
        core.sync_device()
        chosen = int(result["output_ids"].to_numpy().reshape(-1)[0])
        tensor = result["logits"]
        if tensor.dtype == core.bfloat16:
            cpu = tensor.to(core.device("cpu")).contiguous()
            bits = np.empty(cpu.shape, dtype=np.uint16)
            ctypes.memmove(bits.ctypes.data, cpu.data_ptr(), bits.nbytes)
            logits = (bits.astype(np.uint32) << 16).view(np.float32)
        else:
            logits = tensor.to_numpy().astype(np.float32)
        logits = logits.reshape(-1, logits.shape[-1])[-1].copy()
        filename = f"logits-{index:03d}.npy"
        np.save(out / filename, logits, allow_pickle=False)
        step = {
            "index": index,
            "phase": "prefill" if index == 0 else "decode",
            "token_id": chosen,
            "logits_finite": bool(np.isfinite(logits).all()),
            "greedy_matches_logits": chosen == int(np.argmax(logits)),
            "logits_file": filename,
            "logits_sha256": sha256_file(out / filename),
            "execution_report": dict(result["execution_report"]),
        }
        steps.append(step)
        print("STEP_JSON=" + json.dumps(step), flush=True)
        generated.append(chosen)
        past += size
        current = [chosen]
    status, hardware_graph = classify_steps(steps, config["graph"])
    native = json.loads((out / "wheel.manifest.json").read_text())["native_files"]
    report = {
        "status": status,
        "scope": SCOPE,
        "sdk_qualified": False,
        "execution_report_scope": "Public InferEngine output is rank 0 after waiting for every rank; no per-rank graph telemetry is claimed",
        "hardware_graph_observed_for_all_decode": hardware_graph,
        "prompt_token_ids": tokens,
        "generated_token_ids": generated,
        "generated_text": tokenizer.decode(generated),
        "steps": steps,
        "loaded_libraries": mapped_libraries(wheel_root, native),
    }
    write_json_new(out / "worker-report.json", report)
    return report


def run(config):
    validate(config)
    model_lock = json.loads(Path(config["model_lock"]).read_text())
    env_lock = json.loads(Path(config["environment_lock"]).read_text())
    out = isolated_output(
        config["output_root"], [model_lock["model_root"], env_lock["site"]]
    )
    out.mkdir(parents=True, exist_ok=False)
    for name in ("home", "tmp", "logs", "external-runtime"):
        (out / name).mkdir()
    write_json_new(out / "config.json", config)
    report = {
        "format_version": 1,
        "status": "FAILED",
        "scope": SCOPE,
        "sdk_qualified": False,
        "config": config,
        "errors": [],
        "input_lock_sha256": {
            key: sha256_file(config[key]) for key in ("model_lock", "environment_lock")
        },
    }
    try:
        before = {
            "model": verify_tree(model_lock, model_lock["model_root"]),
            "environment": verify_tree(env_lock, env_lock["site"]),
        }
        if sha256_file(env_lock["python"]) != env_lock["python_sha256"]:
            raise ValueError("Python executable changed")
        if (
            sha256_file(config["wheel"]) != config["wheel_sha256"]
            or sha256_file(config["nccl_library"]) != config["nccl_sha256"]
        ):
            raise ValueError("Wheel or NCCL changed")
        import hashlib
        from conformance.sources import _safe_relative

        with zipfile.ZipFile(config["wheel"]) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError("Duplicate wheel member")
            for name in names:
                _safe_relative(name.rstrip("/"))
            native = {
                name: hashlib.sha256(archive.read(name)).hexdigest()
                for name in names
                if name.endswith(".so")
            }
            if not all(
                "infinilm/_lib/" + name in native
                for name in ("libinfiniops.so", "libinfinirt.so", "libinfiniccl.so")
            ):
                raise ValueError("Incomplete wheel runtime")
            archive.extractall(out / "wheel-extracted")
        write_json_new(out / "wheel.manifest.json", {"native_files": native})
        shutil.copy2(config["nccl_library"], out / "external-runtime/libnccl.so.2")
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(out / "home"),
            "TMPDIR": str(out / "tmp"),
            "LANG": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "CUDA_VISIBLE_DEVICES": config["visible_devices"],
            "LD_LIBRARY_PATH": f"{out / 'external-runtime'}:{Path(config['cuda_root']) / 'lib64'}",
        }
        command = _run(
            [
                env_lock["python"],
                "-I",
                "-B",
                str(Path(__file__).resolve()),
                "worker",
                str(out / "config.json"),
            ],
            cwd=out,
            env=env,
            log_path=out / "logs/model.log",
            timeout=1800,
        )
        report["command"] = command
        worker_report = out / "worker-report.json"
        if worker_report.is_file():
            report["result"] = json.loads(worker_report.read_text())
        if command["returncode"] != 0 and not (
            command["returncode"] == 1
            and report.get("result", {}).get("status") == "FUNCTIONAL_GRAPH_FALLBACK"
        ):
            raise ValueError("Model subprocess failed; see logs/model.log")
        after = {
            "model": verify_tree(model_lock, model_lock["model_root"]),
            "environment": verify_tree(env_lock, env_lock["site"]),
        }
        report.update(
            status=report["result"]["status"],
            inputs_before=before,
            inputs_after=after,
            runner_sha256=sha256_file(Path(__file__).resolve()),
        )
    except Exception as error:
        report["errors"].append(str(error))
        traceback.print_exc()
    write_json_new(out / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "worker"))
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = validate(json.loads(args.config.read_text()))
    result = worker(config) if args.action == "worker" else run(config)
    print(json.dumps({"status": result["status"], "scope": SCOPE}))
    return 0 if result["status"] == "REPRESENTATIVE_FUNCTIONAL_COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
