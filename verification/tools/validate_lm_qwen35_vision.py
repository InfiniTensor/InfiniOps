#!/usr/bin/env python3
"""Compare the fixed wheel's real Qwen3.5 image processor, scheduler and vision tower."""

import argparse
import hashlib
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_lm_async_service import load_benchmark, read, require, verify_nccl_mapping, write
from validate_lm_moe_ep import model_identity
from validate_lm_packed_states import compare_affected_rows, record


NUM_BLOCKS = 32
BLOCK_SIZE = 256
DECODE_STEPS = 8
IMAGE_COUNTS = (1, 0, 2)


def images(variant):
    import numpy as np
    from PIL import Image

    sizes = [(96, 128), (96, 96), (128, 96)]
    values = []
    for i, (height, width) in enumerate(sizes):
        y, x = np.indices((height, width))
        channels = ((5 * x + 13 * y + 19 * i) % 256,
                    (17 * x + 3 * y + 23 * i) % 256,
                    (2 * x + 11 * y + 61 * i) % 256)
        rgb = np.stack(channels, axis=-1).astype(np.uint8)
        if variant and i == 0:
            rgb = 255 - rgb
        values.append(Image.fromarray(rgb))
    return [[values[0]], [], values[1:]]


def make_requests(processor, variant):
    from infinilm.llm.request import InferenceRequest
    from infinilm.llm.sampling_params import SamplingParams

    requests, metadata = [], []
    for index, media in enumerate(images(variant)):
        content = [{"type": "image_url"} for _ in media]
        content.append({"type": "text", "text": "Describe the colors and patterns briefly."})
        prompt = processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True,
        )
        processed = processor(prompt, images=media, return_tensors="pt")
        tokens = processed["input_ids"].flatten().tolist()
        require(tokens and len(tokens) + DECODE_STEPS < 1024, "Unexpected processed prompt length")
        image_ids = [f"request-{index}-image-{i}" for i in range(len(media))]
        mappings = processor.get_mm_token_index_list(tokens, image_ids=image_ids)
        require(len(mappings) == IMAGE_COUNTS[index], "Image-token count changed during preprocessing")
        entry = {"prompt_token_ids": tokens, "image_spans": mappings}
        if media:
            pixels = processed["pixel_values"].contiguous().numpy()
            grids = processed["image_grid_thw"].tolist()
            require(pixels.ndim == 2 and len(grids) == len(media), "Incomplete image processor output")
            entry.update(grid_thw=grids, pixel_shape=list(pixels.shape),
                         pixel_sha256=hashlib.sha256(pixels).hexdigest())
        metadata.append(entry)
        requests.append(InferenceRequest(
            request_id=f"request-{index}", prompt=prompt, prompt_token_ids=tokens,
            processed_inputs=processed, mm_token_index_mappings=mappings,
            has_multimodal_inputs=bool(media),
            sampling_params=SamplingParams(max_tokens=DECODE_STEPS + 1, top_k=1, top_p=1.0,
                                          temperature=0.0, ignore_eos=True, seed=19),
        ))
    return requests, metadata


def position_metadata(kwargs, prefill):
    positions = kwargs["position_ids"].to_numpy()
    offsets = kwargs["input_offsets"].to_numpy().tolist()
    require(list(positions.shape) == [3, offsets[-1]], "Missing three-axis position metadata")
    owners = kwargs.get("image_req_ids", [])
    if prefill:
        require(owners == [0, 2, 2] and len(kwargs["pixel_values"]) == sum(IMAGE_COUNTS),
                "Images did not retain their request ownership")
        require((positions[1] != positions[2]).any(), "Vision prefill did not produce spatial positions")
    else:
        require(not owners and "pixel_values" not in kwargs, "Decode unexpectedly resubmitted images")
    return {"image_req_ids": owners, "offsets": offsets,
            "position_sha256": hashlib.sha256(positions.tobytes()).hexdigest(),
            "init_rows": kwargs["mamba_init_state_indices"].to_numpy().tolist(),
            "final_rows": kwargs["mamba_final_state_indices"].to_numpy().tolist()}


def cache_capacity_restored(initial, current):
    # The scheduler retains zero-reference KV pages for eviction on demand.
    # Usable capacity includes those pages. Recurrent rows return to the free list.
    unchanged = ("num_blocks", "block_size", "usable_blocks", "num_mamba_cache_blocks",
                 "num_free_mamba_cache_blocks", "num_used_mamba_cache_blocks")
    return (all(current[name] == initial[name] for name in unchanged)
            and current["num_free_blocks"] + current["num_used_blocks"] == current["num_blocks"])


def exercise(core, native, engine, cache, processor, vocab, preflight, variant,
             request_factory=make_requests):
    from infinilm.llm.request import FinishReason
    from infinilm.llm.scheduler import Scheduler

    requests, metadata = request_factory(processor, variant)
    scheduler = Scheduler(max_batch_size=3, num_blocks=NUM_BLOCKS, block_size=BLOCK_SIZE,
                          max_num_batched_tokens=1536, has_mamba_cache=True, enable_prefix_caching=False)
    empty = scheduler.get_cache_stats()
    for req in requests:
        scheduler.add_request(req)
    if not preflight:
        engine.reset_cache(cache)
    outputs = []
    for index in range(1 if preflight else DECODE_STEPS + 1):
        wave = scheduler.schedule()
        require(wave is not None and wave.scheduled_requests == requests and wave.is_prefill == (index == 0),
                "Scheduler order, cardinality or phase changed")
        kwargs = processor.build_model_inputs(wave, temperature=0.0, top_k=1, top_p=1.0)
        schedule = position_metadata(kwargs, wave.is_prefill)
        native_input = engine._build_input(**kwargs, sample_all_positions=False)
        if preflight:
            return {"preprocessed": metadata, "prefill": schedule}
        current = record(core, native, engine, native_input, schedule["offsets"], vocab)
        if wave.is_prefill:
            require(current["execution"]["mode"] == "eager", "Dynamic vision prefill entered a graph")
        outputs.append({"schedule": schedule, **current})
        scheduler.accept_model_output(requests, (None,) * len(requests), None)
        for req, token in zip(requests, current["tokens"], strict=True):
            req.append_generated_token_id(token)
            if index == DECODE_STEPS:
                req.mark_finished(FinishReason.LENGTH)
        scheduler.complete_requests(requests)
    remaining = scheduler.get_cache_stats()
    require(cache_capacity_restored(empty, remaining)
            and all(req.is_finished() and req.mamba_cache_index is None for req in requests)
            and scheduler.schedule() is None,
            f"Finished multimodal requests retain cache resources: initial={empty}, final={remaining}")
    return {"preprocessed": metadata, "outputs": outputs,
            "tokens": [list(req.generated_token_ids) for req in requests], "resources_released": True}


def validate(job, benchmark):
    fixture = job["fixture"]
    model, lock = Path(fixture["path"]), Path(fixture["lock"])
    require(benchmark.sha256_file(lock) == fixture["lock_sha256"]
            and model_identity(model, lock, benchmark) == fixture["manifest_sha256"],
            "Pretrained model differs from publisher lock")
    base, overlay = Path(job["environment_lock"]), Path(job["overlay"])
    require(benchmark.sha256_file(base) == job["environment_lock_sha256"]
            and benchmark.sha256_file(overlay) == job["overlay_sha256"], "Image environment changed")
    receipt = read(overlay)
    require(receipt["frozen_base_sha256"] == job["environment_lock_sha256"]
            and receipt["status"] == "VISION_RUNTIME_OVERLAY_VERIFIED", "Wrong vision overlay")
    for tree in (read(base), receipt):
        actual = benchmark.tree_manifest(tree["site"])
        require(actual == tree["files"] and benchmark.manifest_digest(actual) == tree["manifest_sha256"],
                "Installed environment tree changed")
    manifest = job["manifest"]
    wheel = Path(manifest["root"])
    benchmark.verify_wheel_tree(wheel, manifest)
    sys.path[:0] = [str(wheel), receipt["site"]]

    import torch
    from infinilm import _core as core
    from infinilm.cache import PagedKVCacheConfig, StaticKVCacheConfig
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import InferEngine, read_hf_config
    from infinilm.lib import _infinilm
    from infinilm.modeling_utils import load_model_state_dict_by_file
    from infinilm.processors.qwen3_5_processor import Qwen35Processor

    require(torch.version.cuda is None and Path(torch.__file__).is_relative_to(receipt["site"]),
            "Image processor did not use the locked CPU Torch")
    torch.set_num_threads(1)
    runtime = job["runtime"]
    config = read_hf_config(str(model))
    require(config["model_type"] == "qwen3_5" and config.get("vision_config"), "Missing physical vision tower")
    preflight, graph = job["preflight"], job["graph"]
    target = core.device("cpu" if preflight else "cuda", 0)
    observed = []
    pid = os.getpid()
    if not preflight:
        proof = benchmark.verify_pid_evidence(runtime, job["python"])
        process = benchmark.parse_process_identity(Path("/proc/self/status").read_text(),
                                                  os.readlink("/proc/self/ns/pid"), pid)
        benchmark.verify_worker_namespace(process, proof)
        visible, gpu = runtime["visible_devices"], job["gpu_identity"]
        benchmark.observe_devices(visible, gpu, None, "before_load", observed)
    core.set_device(target)
    cache = PagedKVCacheConfig(num_blocks=NUM_BLOCKS, block_size=BLOCK_SIZE, max_batch_size=3)
    engine = InferEngine(
        str(model), device=target, distributed_config=DistConfig(1),
        cache_config=StaticKVCacheConfig(3, 1024) if preflight else cache,
        enable_graph_compiling=graph, attention_backend="default" if preflight else "paged-attn",
        weight_load_mode="sync",
    )
    load_model_state_dict_by_file(engine, str(model), dtype=engine.dtype)
    rank, = engine.state_dict()
    keys = sorted(name for name in rank if name.startswith("visual.") or ".visual." in name)
    require(keys, "Official weights did not initialize a vision tower")
    processor = Qwen35Processor(str(model))
    require(processor.processor is not None, "The original image processor could not initialize")
    if not preflight:
        benchmark.observe_devices(visible, gpu, pid, "after_load", observed)
    vocab = config["text_config"]["vocab_size"]
    native = _infinilm.InferEngine
    normal = exercise(core, native, engine, cache, processor, vocab, preflight, False)
    changed = exercise(core, native, engine, cache, processor, vocab, preflight, True)
    require(normal["preprocessed"][1:] == changed["preprocessed"][1:]
            and normal["preprocessed"][0]["prompt_token_ids"] == changed["preprocessed"][0]["prompt_token_ids"]
            and normal["preprocessed"][0]["pixel_sha256"] != changed["preprocessed"][0]["pixel_sha256"],
            "The input mutation changed something besides its own pixels")
    if not preflight:
        compare_affected_rows(normal["outputs"][0], changed["outputs"][0], {0})
        repeated = exercise(core, native, engine, cache, processor, vocab, preflight, False)
        require(repeated["tokens"] == normal["tokens"]
                and [s["sha256"] for s in repeated["outputs"]] == [s["sha256"] for s in normal["outputs"]],
                "Multimodal output changed after reusing the state/cache")
        benchmark.observe_devices(visible, gpu, pid, "after_decode_and_reset", observed)
    loaded = benchmark.loaded_identity(wheel, manifest["native_files"])
    verify_nccl_mapping(loaded, runtime["nccl_library"], runtime["nccl_sha256"])
    return {"status": "REAL_VISION_PREPROCESSOR_AND_CPU_WEIGHTS_VERIFIED" if preflight
            else "REAL_VISION_OUTPUTS_RECORDED", "model_dtype": str(engine.dtype), "visual_keys": keys,
            "prompt_and_output": normal, "one_image_changed": changed, "gpu_observations": observed,
            "ops": loaded["project"]["infinilm/_lib/libinfiniops.so"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path)
    job = read(parser.parse_args().job)
    write(Path(job["report"]), validate(job, load_benchmark(Path(job["runner"]))))


if __name__ == "__main__":
    main()
