#!/usr/bin/env python3
"""Check fixed InfiniLM static-cache row and length handling on Ascend."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import benchmark_lm as benchmark
from probe_metax_lm_checkpoint import verify_import
from probe_metax_published_lm import verify_ascend_device
from validate_lm_moe_ep import model_identity, read_logits, request_prompt_rows, sampled_rows

CACHE_LENGTH = 256
BATCH = 3
CASES = {
    "uniform_identity": ((0, 1, 2), (17, 17, 17)),
    "uniform_permuted": ((2, 0, 1), (17, 17, 17)),
    "nonuniform_identity": ((0, 1, 2), (17, 23, 31)),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def forward(engine, core, values, rows, past):
    batch, count = len(rows), len(values[0])
    total = [length + count for length in past]
    offsets = [step * count for step in range(batch + 1)]
    cumulative = [0]
    for length in total:
        cumulative.append(cumulative[-1] + length)
    positions = [list(range(length, length + count)) for length in past]
    slots = [row * CACHE_LENGTH + pos for row, row_pos in zip(rows, positions) for pos in row_pos]
    return engine.forward_raw(
        input_ids=core.from_list(values, dtype=core.int64),
        position_ids=core.from_list(positions, dtype=core.int64),
        past_kv_lengths=core.from_list(list(past), dtype=core.int32),
        total_kv_lengths=core.from_list(total, dtype=core.int32),
        input_offsets=core.from_list(offsets, dtype=core.int32),
        cu_seqlens=core.from_list(cumulative, dtype=core.int32),
        block_tables=core.from_list([[row] for row in rows], dtype=core.int32),
        slot_mapping=core.from_list(slots, dtype=core.int64),
        sample_all_positions=False, temperature=0.0, top_k=1, top_p=1.0,
    )


def observe(output, core, batch, count, vocab):
    import numpy as np

    logits, native = read_logits(output["logits"], core)
    tokens = output["output_ids"].to_numpy().reshape(-1)
    offsets = [step * count for step in range(batch + 1)]
    sampled = sampled_rows(logits, offsets, batch, vocab)
    require(np.all(np.isfinite(logits)) and tokens.size == batch
            and np.array_equal(np.argmax(sampled, axis=-1), tokens), "Invalid greedy output")
    route = dict(output["execution_report"])
    require(route.get("mode") == "eager", f"Unexpected execution mode: {route}")
    return {"tokens": tokens.tolist(), "logits_sha256": hashlib.sha256(native.tobytes()).hexdigest(),
            "shape": list(logits.shape), "dtype": str(output["logits"].dtype), "execution": route}


def run(args):
    verify_ascend_device(args.gpu, args.ascend_pci_bdf)
    manifest = model_identity(args.model, args.lock, benchmark)
    sys.path.insert(0, str(args.site))
    from infinilm import _core as core
    from infinilm.cache.cache import StaticKVCacheConfig
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import InferEngine, read_hf_config
    from infinilm.modeling_utils import load_model_state_dict_by_file

    libraries = verify_import(args.site)
    expected_libraries = json.loads(args.ascend_libraries_lock.read_text(encoding="utf-8"))
    require(libraries == expected_libraries, "Ascend mapped libraries differ from the fixed wheel")
    print("INPUTS_VERIFIED", flush=True)
    config = read_hf_config(str(args.model))
    require(config["model_type"] == "qwen3", "Expected the pinned published Qwen3 model")
    device = core.device("ascend", args.gpu)
    core.set_device(device)

    cache = StaticKVCacheConfig(max_batch_size=BATCH, max_cache_len=CACHE_LENGTH)
    print("CREATE_ENGINE", flush=True)
    engine = InferEngine(str(args.model), device=device,
                         distributed_config=DistConfig(tp_device_ids=[args.gpu]),
                         cache_config=cache, enable_graph_compiling=False,
                         attention_backend="default", weight_load_mode="sync")
    print("LOAD_PUBLISHED_WEIGHTS", flush=True)
    load_model_state_dict_by_file(engine, str(args.model), dtype=engine.dtype)
    print("PUBLISHED_WEIGHTS_LOADED", flush=True)
    vocab = config["vocab_size"]
    rows, past = CASES[args.case]
    case = {"name": args.case, "rows": rows, "past": past, "prefills": []}
    # Prefill every row independently with a distinct prompt, then gather the
    # corresponding output token into each logical decode row.
    for index, (row, length) in enumerate(zip(rows, past)):
        print("PREFILL", args.case, row, length, flush=True)
        prompt = request_prompt_rows(config, length, BATCH)[index]
        output = forward(engine, core, [prompt], [row], [0])
        case["prefills"].append(observe(output, core, 1, length, vocab))
    print("DECODE", args.case, flush=True)
    values = [item["tokens"] for item in case["prefills"]]
    try:
        output = forward(engine, core, values, rows, past)
    except ValueError as error:
        case["outcome"] = {"status": "REJECTED", "stage": "decode", "type": type(error).__name__,
                           "message": str(error)}
    else:
        case["outcome"] = {"status": "SUCCEEDED", "decode": observe(output, core, BATCH, 1, vocab)}

    print(json.dumps({"status": "COMPLETED", "case": case, "libraries": libraries,
                      "model_manifest": manifest, "model_lock_sha256": benchmark.sha256_file(args.lock),
                      "dtype": str(engine.dtype), "cache_length": CACHE_LENGTH,
                      "device": args.gpu, "pci_bdf": args.ascend_pci_bdf}, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("site", "model", "lock", "ascend-libraries-lock"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument("--ascend-pci-bdf", required=True)
    parser.add_argument("--case", choices=CASES, required=True)
    run(parser.parse_args())
