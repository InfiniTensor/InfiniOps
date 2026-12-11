#!/usr/bin/env python3
"""Collect one installed-wheel process sample for the locked Ascend Qwen3 benchmark."""

import argparse
import json
import os
from pathlib import Path
import sys

import benchmark_lm as benchmark
from probe_metax_lm_checkpoint import SCREEN_WARMUP_REQUESTS, verify_import
from probe_metax_published_lm import screen_latency, verify_ascend_device
from validate_lm_moe_ep import model_identity, request_prompt_rows, run_requests


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run(args):
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    device_policy = plan["device"]
    require(sorted(os.sched_getaffinity(0)) == device_policy["cpus"], "Frozen CPU affinity changed")
    verify_ascend_device(device_policy["npu"], device_policy["pci_bdf"])
    require(benchmark.sha256_file(args.lock) == plan["model_lock_sha256"], "Model lock changed")
    manifest = model_identity(args.model, args.lock, benchmark)
    require(manifest == plan["model_manifest_sha256"], "Published model files changed")
    require(SCREEN_WARMUP_REQUESTS == plan["warmups"], "Warmup count changed")

    sys.path.insert(0, str(args.site))
    from infinilm import _core as core
    from infinilm.cache.cache import StaticKVCacheConfig
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import InferEngine, read_hf_config
    from infinilm.modeling_utils import load_model_state_dict_by_file

    libraries = verify_import(args.site)
    require(libraries == plan["artifacts"][args.artifact]["libraries"], "Loaded libraries changed")
    config = read_hf_config(str(args.model))
    require(config["model_type"] == "qwen3", "Wrong model architecture")
    workload = plan["workload"]
    length, batch, decode = workload["prefill_tokens"], workload["batch"], workload["decode_steps"]
    prompts = request_prompt_rows(config, length, batch)
    require(prompts == workload["prompt_rows"], "Prompt IDs changed")
    device = core.device("ascend", device_policy["npu"])
    core.set_device(device)

    def cache(batch_size):
        return StaticKVCacheConfig(max_batch_size=batch_size, max_cache_len=workload["cache_length"])

    print("CREATE_ENGINE", flush=True)
    engine = InferEngine(str(args.model), device=device,
                         distributed_config=DistConfig(tp_device_ids=[device_policy["npu"]]),
                         cache_config=cache(batch), enable_graph_compiling=False,
                         attention_backend="default", weight_load_mode="sync")
    require(str(engine.dtype) == "bfloat16", "Wrong model precision")
    print("LOAD_PUBLISHED_WEIGHTS", flush=True)
    load_model_state_dict_by_file(engine, str(args.model), dtype=engine.dtype)
    correctness = run_requests(engine, cache, core, benchmark, config, False, ((length, batch, decode),))
    print("TIME_REQUESTS", flush=True)
    measurements = screen_latency(engine, cache, core, config, correctness, plan["timed_requests"])
    print(json.dumps({"status": "COMPLETED", "worker_pid": os.getpid(), "artifact": args.artifact,
                      "plan_sha256": benchmark.sha256_file(args.plan), "model_manifest_sha256": manifest,
                      "model_lock_sha256": plan["model_lock_sha256"], "libraries": libraries,
                      "device": device_policy, "dtype": str(engine.dtype), "correctness": correctness,
                      "measurements": measurements}, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("plan", "site", "model", "lock"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    parser.add_argument("--artifact", choices=("baseline", "candidate"), required=True)
    run(parser.parse_args())
