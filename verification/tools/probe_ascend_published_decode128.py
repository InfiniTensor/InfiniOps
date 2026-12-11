#!/usr/bin/env python3
"""Check 128 eager decode steps and replay after cache reset on Ascend."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import benchmark_lm as benchmark
from probe_metax_lm_checkpoint import verify_import
from probe_metax_published_lm import verify_ascend_device
from validate_lm_moe_ep import model_identity, read_logits, request_prompt_rows, sampled_rows

CACHE_LENGTH = 1024
DECODE_STEPS = 128
WORKLOADS = ((1, 513), (3, 385))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_workload(value):
    try:
        batch, length = map(int, value.split(":"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected BATCH:PREFILL_LENGTH") from error
    if batch < 1 or length < 1:
        raise argparse.ArgumentTypeError("Batch and prefill length must be positive")
    return batch, length


def run_request(engine, core, config, batch, length, attempt):
    import numpy as np

    prompt_rows = request_prompt_rows(config, length, batch)
    _, metadata = benchmark.request_inputs(core, {
        "batch_size": batch, "decode_tokens": DECODE_STEPS, "prompt_token_ids": prompt_rows[0],
    })
    values = core.from_list(prompt_rows, dtype=core.int64)
    steps = []
    for index, fields in enumerate(metadata):
        try:
            output = engine.forward_raw(input_ids=values, **fields)
        except ValueError as error:
            print("FORWARD_REJECTED " + json.dumps({
                "batch": batch, "prefill_length": length, "attempt": attempt,
                "phase": "prefill" if index == 0 else "decode", "step": index,
                "type": type(error).__name__, "message": str(error),
            }), flush=True)
            raise
        logits, native = read_logits(output["logits"], core)
        offsets = fields["input_offsets"].to_numpy().tolist()
        selected = sampled_rows(logits, offsets, batch, config["vocab_size"])
        tokens = output["output_ids"].to_numpy().reshape(-1)
        require(np.all(np.isfinite(logits)) and tokens.size == batch
                and np.array_equal(np.argmax(selected, axis=-1), tokens), "Incorrect greedy output")
        report = dict(output["execution_report"])
        require(report.get("mode") == "eager", f"Unexpected execution mode: {report}")
        steps.append({"tokens": tokens.tolist(), "logits_sha256": hashlib.sha256(native.tobytes()).hexdigest(),
                      "shape": list(logits.shape), "dtype": str(output["logits"].dtype), "execution": report})
        values = output["output_ids"].view([batch, 1])
        if index in (0, 1, 32, 64, 96, DECODE_STEPS):
            print("STEP", batch, length, attempt, index, flush=True)
    require(len(steps) == DECODE_STEPS + 1, "Missing decode steps")
    return steps


def run(args):
    workloads_requested = args.workload or WORKLOADS
    require(len(set(workloads_requested)) == len(workloads_requested), "Duplicate workload")
    require(all(length + DECODE_STEPS <= args.cache_length for _, length in workloads_requested),
            "Every workload must fit 128 decode steps in the configured cache")
    verify_ascend_device(args.gpu, args.ascend_pci_bdf)
    manifest = model_identity(args.model, args.lock, benchmark)
    sys.path.insert(0, str(args.site))
    from infinilm import _core as core
    from infinilm.cache.cache import StaticKVCacheConfig
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import InferEngine, read_hf_config
    from infinilm.modeling_utils import load_model_state_dict_by_file

    libraries = verify_import(args.site)
    expected = json.loads(args.ascend_libraries_lock.read_text(encoding="utf-8"))
    require(libraries == expected, "Ascend mapped libraries differ from the fixed wheel")
    print("INPUTS_VERIFIED", flush=True)
    config = read_hf_config(str(args.model))
    require(config["model_type"] == "qwen3", "Expected the pinned published Qwen3 model")
    device = core.device("ascend", args.gpu)
    core.set_device(device)

    def cache(batch):
        return StaticKVCacheConfig(max_batch_size=batch, max_cache_len=args.cache_length)

    print("CREATE_ENGINE", flush=True)
    engine = InferEngine(str(args.model), device=device,
                         distributed_config=DistConfig(tp_device_ids=[args.gpu]),
                         cache_config=cache(max(batch for batch, _ in workloads_requested)),
                         enable_graph_compiling=False,
                         attention_backend="default", weight_load_mode="sync")
    print("LOAD_PUBLISHED_WEIGHTS", flush=True)
    load_model_state_dict_by_file(engine, str(args.model), dtype=engine.dtype)
    print("PUBLISHED_WEIGHTS_LOADED", flush=True)
    workloads = []
    for batch, length in workloads_requested:
        attempts = []
        for attempt in ("initial", "after_reset"):
            print("RESET_CACHE", batch, length, attempt, flush=True)
            engine.reset_cache(cache(batch))
            print("REQUEST", batch, length, attempt, flush=True)
            attempts.append(run_request(engine, core, config, batch, length, attempt))
        require(attempts[0] == attempts[1], f"Replaying after reset changed B{batch}/{length} observations")
        workloads.append({"batch": batch, "prefill_length": length, "attempts": attempts})

    print(json.dumps({"status": "COMPLETED", "workloads": workloads, "decode_steps": DECODE_STEPS,
                      "cache_length": args.cache_length, "model_manifest": manifest,
                      "model_lock_sha256": benchmark.sha256_file(args.lock), "dtype": str(engine.dtype),
                      "libraries": libraries, "gpu": args.gpu, "pci_bdf": args.ascend_pci_bdf},
                     allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("site", "model", "lock", "ascend-libraries-lock"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument("--ascend-pci-bdf", required=True)
    parser.add_argument("--workload", action="append", type=parse_workload, metavar="BATCH:PREFILL_LENGTH")
    parser.add_argument("--cache-length", type=int, default=CACHE_LENGTH)
    run(parser.parse_args())
