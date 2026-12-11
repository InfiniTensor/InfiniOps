#!/usr/bin/env python3
"""Compare the pinned published Qwen3 model through the real paged backend."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import sys

import benchmark_lm as benchmark
from metax_device import verify_worker_placement
from probe_metax_lm_checkpoint import verify_import
from validate_lm_moe_ep import model_identity, read_logits, request_prompt_rows, sampled_rows

BLOCK_SIZE = 256
DEVICE_PCI = "0000:3c:00.0"
DECODE_BY_PREFILL = {255: 16, 257: 16, 2048: 128, 8192: 16}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_device(index):
    import torch

    require(torch.__version__ == "2.6.0+metax3.5.3.9" and torch._C._GLIBCXX_USE_CXX11_ABI,
            "Unrecognized vendor Torch and ABI")
    torch.set_num_threads(1)
    torch.cuda.set_device(index)
    require(torch.cuda.get_device_name(index) == "MetaX C500", "Unrecognized device model")
    runtime = ctypes.CDLL("/opt/maca/lib/libmcruntime.so")
    get_pci = runtime.mcDeviceGetPCIBusId
    get_pci.argtypes = (ctypes.c_char_p, ctypes.c_int, ctypes.c_int)
    get_pci.restype = ctypes.c_int
    buffer = ctypes.create_string_buffer(64)
    require(get_pci(buffer, len(buffer), index) == 0 and buffer.value.decode().lower() == DEVICE_PCI,
            "Selected device is outside the admitted physical C500")


def physical_pages(prefill, decode):
    page_count = (prefill + decode + BLOCK_SIZE - 1) // BLOCK_SIZE
    return tuple(range(1, 2 * page_count, 2))


def paged_metadata(core, past, count, pages):
    positions = list(range(past, past + count))
    slots = [pages[i // BLOCK_SIZE] * BLOCK_SIZE + i % BLOCK_SIZE for i in positions]
    fields = {
        "position_ids": core.from_list([positions], dtype=core.int64),
        "past_kv_lengths": core.from_list([past], dtype=core.int32),
        "total_kv_lengths": core.from_list([past + count], dtype=core.int32),
        "input_offsets": core.from_list([0, count], dtype=core.int32),
        "cu_seqlens": core.from_list([0, past + count], dtype=core.int32),
        "block_tables": core.from_list([list(pages)], dtype=core.int32),
        "slot_mapping": core.from_list(slots, dtype=core.int64),
    }
    return fields, slots


def run(args):
    import numpy as np

    decode = DECODE_BY_PREFILL[args.prefill]
    pages = physical_pages(args.prefill, decode)
    phase = "device_admission"
    report = {
        "case": {"batch": 1, "prefill_tokens": args.prefill, "decode_steps": decode,
                 "graph_requested": args.graph, "attention_backend": "paged-attn",
                 "block_size": BLOCK_SIZE, "physical_pages": pages},
        "device_pci": DEVICE_PCI,
        "steps": [],
    }
    try:
        verify_device(args.gpu)
        phase = "model_identity"
        report["model_lock_sha256"] = benchmark.sha256_file(args.lock)
        report["model_manifest"] = model_identity(args.model, args.lock, benchmark)
        sys.path.insert(0, str(args.site))
        from infinilm import _core as core
        from infinilm.cache.cache import PagedKVCacheConfig
        from infinilm.distributed import DistConfig
        from infinilm.infer_engine import InferEngine, read_hf_config
        from infinilm.modeling_utils import load_model_state_dict_by_file

        phase = "library_identity"
        report["libraries"] = verify_import(args.site)
        if args.libraries is not None:
            expected = json.loads(args.libraries.read_text(encoding="utf-8"))
            require(report["libraries"] == expected, "Mapped libraries differ from the fixed wheel")
        config = read_hf_config(str(args.model))
        require(config["model_type"] == "qwen3" and config["max_position_embeddings"] >= args.prefill + decode,
                "This request requires the fixed Qwen3 context capacity")
        device = core.device("metax", args.gpu)
        core.set_device(device)
        phase = "engine_create"
        cache = PagedKVCacheConfig(pages[-1] + 1, BLOCK_SIZE, 1)
        engine = InferEngine(str(args.model), device=device,
                             distributed_config=DistConfig(tp_device_ids=[args.gpu]),
                             cache_config=cache, enable_graph_compiling=args.graph,
                             attention_backend="paged-attn", weight_load_mode="sync")
        require(engine.enable_paged_attn, "Engine did not preserve the paged cache configuration")
        report["model_dtype"] = str(engine.dtype)
        require(report["model_dtype"] == "bfloat16", "Unexpected model dtype")
        phase = "load_published_weights"
        load_model_state_dict_by_file(engine, str(args.model), dtype=engine.dtype)
        phase = "worker_placement"
        report["worker_device"] = verify_worker_placement(args.gpu)

        prompt = request_prompt_rows(config, args.prefill, 1)
        report["prompt_sha256"] = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
        values = core.from_list(prompt, dtype=core.int64)
        past = 0
        for step in range(decode + 1):
            phase = f"forward_{step}"
            count = args.prefill if step == 0 else 1
            metadata, slots = paged_metadata(core, past, count, pages)
            output = engine.forward_raw(input_ids=values, **metadata, sample_all_positions=False,
                                        temperature=0.0, top_k=1, top_p=1.0)
            phase = f"validate_{step}"
            logits, native = read_logits(output["logits"], core)
            sampled = sampled_rows(logits, [0, count], 1, config["vocab_size"])
            tokens = output["output_ids"].to_numpy().reshape(-1)
            require(np.all(np.isfinite(logits)) and tokens.size == 1 and
                    np.array_equal(np.argmax(sampled, axis=-1), tokens),
                    "Nonfinite logits or greedy token mismatch")
            actual = dict(output["execution_report"])
            require(actual["mode"] in {"eager", "host_replay", "device_graph", "mixed_graph"}
                    and (args.graph or actual["mode"] == "eager"), "Unexpected execution mode")
            report["steps"].append({
                "step": step, "past": past, "total": past + count,
                "physical_slot_first": slots[0], "physical_slot_last": slots[-1],
                "tokens": tokens.tolist(), "logits_sha256": hashlib.sha256(native.tobytes()).hexdigest(),
                "shape": list(logits.shape), "dtype": str(output["logits"].dtype),
                "execution": actual,
            })
            past += count
            values = output["output_ids"].view([1, 1])
        phase = "post_execution_identity"
        core.sync_device()
        require(verify_worker_placement(args.gpu) == report["worker_device"], "MetaX worker placement changed")
        require(verify_import(args.site) == report["libraries"], "Mapped libraries changed during execution")
    except Exception as error:
        print(json.dumps({**report, "status": "REJECTED", "phase": phase,
                          "error_type": type(error).__name__, "error": str(error)},
                         allow_nan=False), flush=True)
        return 2
    print(json.dumps({**report, "status": "COMPLETED"}, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("site", "model", "lock"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--prefill", type=int, choices=tuple(DECODE_BY_PREFILL), required=True)
    parser.add_argument("--libraries", type=Path)
    parser.add_argument("--graph", action="store_true")
    raise SystemExit(run(parser.parse_args()))
