#!/usr/bin/env python3
"""Exercise a verified public checkpoint using an isolated fixed InfiniLM wheel."""

import argparse
import hashlib
import inspect
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_lm_async_service import load_benchmark, read, require, verify_nccl_mapping, write
from validate_lm_moe_ep import model_identity, read_logits, run_requests


def execute(job, benchmark):
    item = job["fixture"]
    model, lock = Path(item["path"]), Path(item["lock"])
    require(benchmark.sha256_file(lock) == item["lock_sha256"]
            and model_identity(model, lock, benchmark) == item["manifest_sha256"],
            "Publisher checkpoint identity changed")
    manifest = job["manifest"]
    site = Path(manifest["root"])
    benchmark.verify_wheel_tree(site, manifest)
    sys.path.insert(0, str(site))

    from infinilm import _core as core
    from infinilm.cache.cache import StaticKVCacheConfig
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import InferEngine, read_hf_config
    from infinilm.modeling_utils import load_model_state_dict_by_file

    config = read_hf_config(str(model))
    preflight = job["preflight"]
    graph = job["graph"]
    workloads = job["workloads"]
    capacity = max(length + decode for length, _, decode in workloads)
    require(capacity <= config.get("max_position_embeddings", capacity), "Context exceeds model capacity")

    def cache(batch):
        return StaticKVCacheConfig(max_batch_size=batch, max_cache_len=capacity)

    runtime = job["runtime"]
    options = {"device": core.device("cpu" if preflight else "cuda", 0),
               "distributed_config": DistConfig(1),
               "cache_config": cache(max(batch for _, batch, _ in workloads)),
               "enable_graph_compiling": graph, "attention_backend": "default",
               "weight_load_mode": "sync"}
    inspect.signature(InferEngine).bind(str(model), **options)
    loaded = benchmark.loaded_identity(site, manifest["native_files"])
    verify_nccl_mapping(loaded, runtime["nccl_library"], runtime["nccl_sha256"])
    ops = loaded["project"]["infinilm/_lib/libinfiniops.so"]
    identity = {"model_type": config["model_type"], "dtype": config["torch_dtype"],
                "quantization": config.get("quantization_config"), "ops": ops}
    if preflight:
        from tokenizers import Tokenizer

        tokens = Tokenizer.from_file(str(model / "tokenizer.json")).encode(
            "InfiniLM inference verification. 中文测试。").ids
        require(tokens and all(0 <= t < config["vocab_size"] for t in tokens),
                "Tokenizer produced invalid IDs")
        if job.get("load_cpu_weights"):
            require(config.get("quantization_config") is None, "CPU load probe expects plain weights")
            core.set_device(options["device"])
            engine = InferEngine(str(model), **options)
            load_model_state_dict_by_file(engine, str(model), dtype=engine.dtype)
            ranks = engine.state_dict()
            require(len(ranks) == 1 and ranks[0], "Expected an initialized single-rank model")
            weights = {}
            for key, parameter in sorted(ranks[0].items()):
                tensor = core.Tensor(parameter)
                _, native = read_logits(tensor, core)
                weights[key] = {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
                                "sha256": hashlib.sha256(native).hexdigest()}
            return {"status": "PUBLIC_CHECKPOINT_CPU_WEIGHTS_LOADED", "tokenizer_ids": tokens,
                    "parameters": weights, **identity}
        return {"status": "PUBLIC_CONFIG_TOKENIZER_AND_WHEEL_VERIFIED", "tokenizer_ids": tokens, **identity}

    pid = os.getpid()
    proof = benchmark.verify_pid_evidence(runtime, job["python"])
    process = benchmark.parse_process_identity(Path("/proc/self/status").read_text(),
                                               os.readlink("/proc/self/ns/pid"), pid)
    benchmark.verify_worker_namespace(process, proof)
    observations = []
    visible, gpu = runtime["visible_devices"], job["gpu_identity"]
    benchmark.observe_devices(visible, gpu, None, "before_loading_checkpoint", observations)
    core.set_device(options["device"])
    engine = InferEngine(str(model), **options)
    load_model_state_dict_by_file(engine, str(model), dtype=engine.dtype)
    benchmark.observe_devices(visible, gpu, pid, "checkpoint_loaded", observations)
    # Reissue the first request after exercising another batch and decode length.
    # Compare state-dependent outputs rather than graph compilation counters.
    results = run_requests(engine, cache, core, benchmark, config, graph, [*workloads, workloads[0]])
    repeat = results.pop()
    for expected, actual in zip(results[0]["steps"], repeat["steps"], strict=True):
        require(all(expected[key] == actual[key] for key in ("logits_sha256", "tokens", "shape", "dtype")),
                "A request changed after resetting the model cache")
    benchmark.observe_devices(visible, gpu, pid, "after_reset_and_decode", observations)
    verify_nccl_mapping(benchmark.loaded_identity(site, manifest["native_files"]),
                        runtime["nccl_library"], runtime["nccl_sha256"])
    return {"status": "PUBLIC_CHECKPOINT_OUTPUTS_RECORDED", **identity, "results": results,
            "repeated_after_reset": repeat, "gpu_observations": observations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path)
    args = parser.parse_args()
    job = read(args.job)
    write(Path(job["report"]), execute(job, load_benchmark(Path(job["runner"]))))


if __name__ == "__main__":
    main()
