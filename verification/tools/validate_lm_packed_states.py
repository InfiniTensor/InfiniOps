#!/usr/bin/env python3
"""Compare packed recurrent requests and mixed media using the unchanged LM wheel."""

import argparse
import hashlib
from itertools import accumulate
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_lm_async_service import load_benchmark, read, require, verify_nccl_mapping, write
from validate_lm_moe_ep import model_identity, read_logits, sampled_rows


BLOCK_SIZE = 256
NUM_BLOCKS = 64
BLOCKS = ((17, 4), (29, 8), (12, 31))
ROWS = (6, 2, 11)
DECODE = 8


def packed_layout(past, lengths, blocks):
    require(len(past) == len(lengths) == len(blocks) and lengths, "Incomplete request vectors")
    total = [p + n for p, n in zip(past, lengths)]
    require(all(p >= 0 and n > 0 and end <= len(table) * BLOCK_SIZE
                for p, n, end, table in zip(past, lengths, total, blocks)), "Invalid page extent")
    return {
        "input_offsets": list(accumulate(lengths, initial=0)),
        "cu_seqlens": list(accumulate(total, initial=0)),
        "total_sequence_lengths": total,
        "position_ids": [i for p, end in zip(past, total) for i in range(p, end)],
        "slot_mapping": [table[i // BLOCK_SIZE] * BLOCK_SIZE + i % BLOCK_SIZE
                         for table, p, end in zip(blocks, past, total) for i in range(p, end)],
    }


def make_input(core, native, chunks, past, axes, blocks, state=None, media=None):
    layout = packed_layout(past, [len(x) for x in chunks], blocks)
    values = {key: core.from_list(value, dtype=getattr(core, dtype))._underlying
              for key, value, dtype in (
                  ("past_sequence_lengths", past, "int32"),
                  ("total_sequence_lengths", layout["total_sequence_lengths"], "int32"),
                  ("input_offsets", layout["input_offsets"], "int32"),
                  ("cu_seqlens", layout["cu_seqlens"], "int32"),
                  ("block_tables", [list(table) for table in blocks], "int32"),
                  ("slot_mapping", layout["slot_mapping"], "int64"),
                  ("position_ids", [layout["position_ids"]] * axes if axes > 1
                   else layout["position_ids"], "int64"),
              )}
    if state is not None:
        values.update(mamba_init_state_indices=core.from_list(state[0], dtype=core.int32)._underlying,
                      mamba_final_state_indices=core.from_list(state[1], dtype=core.int32)._underlying)
    if media:
        values.update(media)
    ids = core.from_list([[token for row in chunks for token in row]], dtype=core.int64)
    return native.Input(ids._underlying, **values, sample_all_positions=False, temperature=0.0,
                        top_k=1, top_p=1.0), layout["input_offsets"]


def record(core, native, engine, inputs, offsets, vocab):
    import numpy as np

    result = native.forward(engine, inputs)
    logits = core.Tensor(result.logits)
    values, bits = read_logits(logits, core)
    rows = sampled_rows(values, offsets, len(offsets) - 1, vocab)
    native_rows = sampled_rows(bits, offsets, len(offsets) - 1, vocab)
    tokens = core.Tensor(result.output_ids).to_numpy().reshape(-1)
    require(np.isfinite(values).all() and np.array_equal(np.argmax(rows, axis=1), tokens),
            "Invalid packed logits or sampled token IDs")
    return {"sha256": hashlib.sha256(bits.tobytes()).hexdigest(),
            "last_row_sha256": [hashlib.sha256(row.tobytes()).hexdigest() for row in native_rows],
            "shape": list(logits.shape), "dtype": str(logits.dtype), "tokens": tokens.tolist(),
            "execution": dict(result.execution_report)}


def media_inputs(core, sizes, query_count, *, changed=False):
    import numpy as np

    pixels, bounds, targets = [], [], []
    for request, patches in enumerate(sizes):
        # Rectangular patch grids exercise dynamic position embedding and resampling.
        grids = [[2, 2], [2, 1]] if patches == 2 else [[1, 2]]
        shape = (patches, 3, 28, 28)
        rng = np.random.default_rng(5177 + request + (613 if changed and request == 0 else 0))
        array = rng.uniform(-0.9, 0.9, size=shape).astype(np.float16)
        pixels.append(core.from_numpy(array)._underlying)
        span = np.array([[[1 + k * query_count, 1 + (k + 1) * query_count]
                          for k in range(patches)]], dtype=np.int64)
        bounds.append(core.from_numpy(span)._underlying)
        targets.append(core.from_list(grids, dtype=core.int64)._underlying)
    return {"pixel_values": pixels, "image_bound": bounds, "tgt_sizes": targets,
            "image_req_ids": [2, 0]}


def compare_affected_rows(reference, changed, affected):
    before, after = reference["last_row_sha256"], changed["last_row_sha256"]
    require(len(before) == len(after), "Changed request count")
    require({i for i, (a, b) in enumerate(zip(before, after)) if a != b} == affected,
            "Changing media or initial state did not affect exactly its owner")


def run_case(core, native, engine, cache, config, axes, mechanism, graph):
    vocab = config.get("text_config", config)["vocab_size"]
    is_media = mechanism == "media"
    lengths = (17, 9, 13) if is_media else (17, 129, 255)
    blocks = list(BLOCKS)
    rows = list(ROWS)
    prompt = [[11 + (i * 13 + row * 31) % (vocab - 11) for i in range(length)]
              for row, length in enumerate(lengths)]

    def run(changed=False, rebound=False):
        engine.reset_cache(cache)
        pages = blocks[::-1] if rebound else blocks
        owners = rows[::-1] if rebound else rows
        past = [0] * len(lengths)
        reports = []
        for step in range(DECODE + 1):
            chunks = prompt if step == 0 else [[5 + step + row * 7] for row in range(len(lengths))]
            state, media = None, None
            if is_media and step == 0:
                media = media_inputs(core, (2, 1), config["query_num"], changed=changed)
            if not is_media:
                initial = [0] * len(rows) if step == 0 else list(owners)
                if changed and step == 1:
                    initial[1] = 0
                state = (initial, owners)
            inputs, offsets = make_input(core, native, chunks, past, axes, pages, state, media)
            reports.append(record(core, native, engine, inputs, offsets, vocab))
            past = [p + len(chunk) for p, chunk in zip(past, chunks)]
        return reports

    original, rebound, changed = run(), run(rebound=True), run(changed=True)
    for a, b in zip(original, rebound):
        require({k: v for k, v in a.items() if k != "execution"}
                == {k: v for k, v in b.items() if k != "execution"},
                "Reset plus rebind changed request output")
    compare_affected_rows(original[0 if is_media else 1], changed[0 if is_media else 1],
                          {2} if is_media else {1})
    if not graph:
        require(all(s["execution"]["mode"] == "eager" for series in (original, rebound, changed)
                    for s in series), "Eager configuration used a graph")
    if is_media:
        require(all(series[0]["execution"]["mode"] == "eager" for series in (original, rebound, changed)),
                "Dynamic visual prefill entered graph capture")
    return {"original": original, "reset_rebound": rebound, "one_request_changed": changed}


def packed_tensor_parallel_size(job):
    size = job.get("tensor_parallel_size", 1)
    require(type(size) is int and size > 0, "Packed validation requires a positive tensor-parallel size")
    if job["preflight"]:
        require(size == 1, "Packed CPU weight preflight requires a single rank")
    else:
        visible = job["runtime"]["visible_devices"].split(",")
        require(len(visible) == size and all(index.isascii() and index.isdecimal() for index in visible)
                and len({int(index) for index in visible}) == size,
                "Packed parallel ranks differ from the admitted GPU ordinals")
    return size


def execute(job, benchmark):
    tp = packed_tensor_parallel_size(job)
    item = job["fixture"]
    root, lock = Path(item["path"]), Path(item["lock"])
    require(benchmark.sha256_file(lock) == item["lock_sha256"]
            and model_identity(root, lock, benchmark) == item["manifest_sha256"], "Fixture identity changed")
    manifest = job["manifest"]
    site = Path(manifest["root"])
    benchmark.verify_wheel_tree(site, manifest)
    sys.path.insert(0, str(site))
    from infinilm import _core as core
    from infinilm.cache import PagedKVCacheConfig, StaticKVCacheConfig
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import InferEngine, read_hf_config
    from infinilm.lib import _infinilm
    from infinilm.modeling_utils import load_model_state_dict_by_file

    runtime = job["runtime"]
    mechanism = job["mechanism"]
    expected = {"media": {"minicpmv"}, "recurrent": {"qwen3_next", "qwen3_5", "qwen3_5_moe"}}
    config = read_hf_config(str(root))
    require(config["model_type"] in expected[mechanism], "Wrong mechanism fixture")
    native = _infinilm.InferEngine
    loaded = benchmark.loaded_identity(site, manifest["native_files"])
    verify_nccl_mapping(loaded, runtime["nccl_library"], runtime["nccl_sha256"])
    identity = {"ops": loaded["project"]["infinilm/_lib/libinfiniops.so"], "model_type": config["model_type"]}
    preflight = job["preflight"]
    device = core.device("cpu" if preflight else "cuda", 0)
    cache = PagedKVCacheConfig(num_blocks=NUM_BLOCKS, block_size=BLOCK_SIZE, max_batch_size=3)
    graph = job["graph"]
    observations = []
    if not preflight:
        pid = os.getpid()
        proof = benchmark.verify_pid_evidence(runtime, job["python"])
        process = benchmark.parse_process_identity(Path("/proc/self/status").read_text(),
                                                  os.readlink("/proc/self/ns/pid"), pid)
        benchmark.verify_worker_namespace(process, proof)
        visible, gpu = runtime["visible_devices"], job["gpu_identity"]
        benchmark.observe_devices(visible, gpu, None, "before_load", observations)
    core.set_device(device)
    engine = InferEngine(str(root), device=device, distributed_config=DistConfig(tp),
                         cache_config=StaticKVCacheConfig(3, 512) if preflight else cache,
                         enable_graph_compiling=graph, attention_backend="default" if preflight else "paged-attn",
                         weight_load_mode="sync")
    load_model_state_dict_by_file(engine, str(root), dtype=engine.dtype)
    axes = engine.position_id_axes
    if preflight:
        rank, = engine.state_dict()
        state = ([0, 0, 0], list(ROWS)) if mechanism == "recurrent" else None
        media = media_inputs(core, (2, 1), config["query_num"]) if mechanism == "media" else None
        make_input(core, native, [[1] * 17, [2] * 9, [3] * 13], [0, 0, 0], axes, list(BLOCKS), state, media)
        return {"status": "FIXED_WEIGHT_LOADER_AND_PACKED_NATIVE_INPUT_VERIFIED",
                "parameter_keys": sorted(rank), "position_axes": axes, **identity}
    benchmark.observe_devices(visible, gpu, pid, "after_load", observations)
    report = run_case(core, native, engine, cache, config, axes, mechanism, graph)
    benchmark.observe_devices(visible, gpu, pid, "after_decode", observations)
    verify_nccl_mapping(benchmark.loaded_identity(site, manifest["native_files"]),
                        runtime["nccl_library"], runtime["nccl_sha256"])
    return {"status": "PACKED_MODEL_OUTPUTS_RECORDED", "results": report, "tensor_parallel_size": tp,
            "gpu_observations": observations, **identity}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path)
    job = read(parser.parse_args().job)
    write(Path(job["report"]), execute(job, load_benchmark(Path(job["runner"]))))


if __name__ == "__main__":
    main()
