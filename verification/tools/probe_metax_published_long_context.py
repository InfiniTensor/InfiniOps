#!/usr/bin/env python3
"""Check the exact published Qwen3 checkpoint and pinned MetaX wheels over long requests."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import benchmark_lm as benchmark
from metax_device import verify_worker_placement
from probe_metax_lm_checkpoint import verify_import
from probe_metax_published_paged import DEVICE_PCI, require, verify_device
from validate_lm_moe_ep import model_identity, read_logits, request_prompt_rows, sampled_rows


CASES = {2048: (4096, 128), 8192: (16384, 16)}


def compare_request(args, report):
    import numpy as np

    verify_device(args.gpu)
    report["phase"] = "model_identity"
    report["model_lock_sha256"] = benchmark.sha256_file(args.lock)
    report["model_manifest"] = model_identity(args.model, args.lock, benchmark)
    sys.path.insert(0, str(args.site))
    from infinilm import _core as core
    from infinilm.cache.cache import StaticKVCacheConfig
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import InferEngine, read_hf_config
    from infinilm.modeling_utils import load_model_state_dict_by_file

    report["phase"] = "library_identity"
    report["libraries"] = verify_import(args.site)
    expected = json.loads(args.libraries.read_text(encoding="utf-8"))
    require(report["libraries"] == expected, "Mapped libraries differ from the fixed wheel")
    config = read_hf_config(str(args.model))
    capacity, decode = CASES[args.prefill]
    require(config["model_type"] == "qwen3" and config["max_position_embeddings"] >= capacity,
            "This request requires the fixed Qwen3 context capacity")
    device = core.device("metax", args.gpu)
    core.set_device(device)
    report["phase"] = "engine_create"
    cache = StaticKVCacheConfig(max_batch_size=1, max_cache_len=capacity)
    engine = InferEngine(str(args.model), device=device, distributed_config=DistConfig(tp_device_ids=[args.gpu]),
                         cache_config=cache, enable_graph_compiling=args.graph,
                         attention_backend="default", weight_load_mode="sync")
    require(not engine.enable_paged_attn, "Engine did not preserve the static-cache route")
    report["model_dtype"] = str(engine.dtype)
    require(report["model_dtype"] == "bfloat16", "Unexpected model dtype")
    report["phase"] = "load_published_weights"
    load_model_state_dict_by_file(engine, str(args.model), dtype=engine.dtype)
    report["phase"] = "worker_placement"
    report["worker_device"] = verify_worker_placement(args.gpu)
    engine.reset_cache(cache)
    prompt = request_prompt_rows(config, args.prefill, 1)
    report["prompt_sha256"] = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
    values, requests = benchmark.request_inputs(core, {
        "batch_size": 1, "decode_tokens": decode, "prompt_token_ids": prompt[0],
    })
    for step, metadata in enumerate(requests):
        report["phase"] = f"forward_{step}"
        result = engine.forward_raw(input_ids=values, **metadata)
        report["phase"] = f"validate_{step}"
        logits, native = read_logits(result["logits"], core)
        offsets = metadata["input_offsets"].to_numpy().tolist()
        sampled = sampled_rows(logits, offsets, 1, config["vocab_size"])
        tokens = result["output_ids"].to_numpy().reshape(-1)
        require(np.isfinite(logits).all() and tokens.size == 1
                and np.array_equal(np.argmax(sampled, axis=-1), tokens),
                "Nonfinite logits, invalid output, or greedy token mismatch")
        actual = dict(result["execution_report"])
        require(actual["mode"] in {"eager", "host_replay", "device_graph", "mixed_graph"}
                and (args.graph or actual["mode"] == "eager"), "Unexpected execution mode")
        report["steps"].append({
            "step": step, "total_kv": args.prefill + step, "tokens": tokens.tolist(),
            "logits_sha256": hashlib.sha256(native.tobytes()).hexdigest(),
            "shape": list(logits.shape), "dtype": str(result["logits"].dtype), "execution": actual,
        })
        values = result["output_ids"].view([1, 1])
    core.sync_device()
    report["phase"] = "post_execution_identity"
    require(verify_worker_placement(args.gpu) == report["worker_device"], "MetaX worker placement changed")
    require(verify_import(args.site) == expected, "Mapped libraries changed during execution")
    report["phase"] = "done"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("site", "model", "lock", "libraries"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--prefill", type=int, choices=tuple(CASES), required=True)
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    capacity, decode = CASES[args.prefill]
    report = {
        "case": {"batch": 1, "prefill_tokens": args.prefill, "decode_steps": decode,
                 "graph_requested": args.graph, "cache": "static", "capacity": capacity,
                 "attention_backend": "default", "weight_load_mode": "sync"},
        "device_pci": DEVICE_PCI, "phase": "device_admission", "steps": [],
    }
    try:
        compare_request(args, report)
    except Exception as error:
        print(json.dumps({**report, "status": "REJECTED", "error_type": type(error).__name__,
                          "error": str(error)}, allow_nan=False), flush=True)
        return 2
    print(json.dumps({**report, "status": "COMPLETED"}, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
