#!/usr/bin/env python3
"""Verify the fixed InfiniLM's expert placement, collectives and logits."""

import argparse
import ctypes
import hashlib
import inspect
import os
from pathlib import Path
import re
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_lm_async_service import load_benchmark, read, require, verify_nccl_mapping, write


EXPERT = re.compile(r"model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.gate_proj\.weight")
DOWN = re.compile(r"model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.down_proj\.weight")
EP_BACKENDS = {"local_allreduce", "allgather_reducescatter"}
WORKLOADS = ((17, 1, 16), (129, 3, 16))


def expert_placement(rank_keys, layers, experts, backend):
    """Validate actual native state keys on each rank, including every layer."""
    ranks = len(rank_keys)
    require(ranks and layers and experts, "Missing ranks, layers or expert configuration")
    partitions = []
    for rank, keys in enumerate(rank_keys):
        actual = {layer: set() for layer in range(layers)}
        for name in keys:
            match = EXPERT.fullmatch(name)
            if match:
                layer, expert = map(int, match.groups())
                require(layer in actual, "Unknown MoE layer in rank parameters")
                actual[layer].add(expert)
        if backend in EP_BACKENDS:
            each, extra = divmod(experts, ranks)
            start = rank * each + min(rank, extra)
            expected = set(range(start, start + each + (rank < extra)))
        else:
            expected = set(range(experts))
        require(expected and all(ids == expected for ids in actual.values()),
                f"Wrong experts on rank {rank}: {actual}; expected {sorted(expected)}")
        partitions.append({"rank": rank, "global_experts": sorted(expected), "moe_layers": layers})
    return partitions


def model_identity(path, lock, benchmark):
    record = read(lock)
    tree = benchmark.tree_manifest(path)
    if lock.is_relative_to(path):
        tree.pop(lock.relative_to(path).as_posix())
    require(tree == record["files"] and benchmark.manifest_digest(tree) == record["manifest_sha256"],
            f"Model changed: {path}")
    return record["manifest_sha256"]


def prepare(job, benchmark):
    from safetensors.numpy import load_file, save_file

    source = Path(job["source"])
    source_lock = source / "fixture.lock.json"
    expected = job["source_manifest_sha256"]
    require(model_identity(source, source_lock, benchmark) == expected, "Wrong source fixture")
    config = read(source / "config.json")
    require(config["model_type"] == "qwen3_moe" and config["num_experts"] == 4
            and config["num_experts_per_tok"] == 2, "Expected four-expert top-2 Qwen3MoE")
    root = Path(job["output"])
    root.mkdir()
    fixtures = {
        "original": {"path": str(source), "lock": str(source_lock),
                     "lock_sha256": benchmark.sha256_file(source_lock), "manifest_sha256": expected},
    }
    for group in (0, 1):
        name = f"without_partition_{group}"
        dest = root / name
        dest.mkdir()
        (dest / "config.json").write_bytes((source / "config.json").read_bytes())
        tensors = load_file(str(source / "model.safetensors"))
        changed = []
        for key, weight in tensors.items():
            match = DOWN.fullmatch(key)
            if match and int(match[2]) // 2 == group:
                require(bool(weight.any()), f"Inactive source weight: {key}")
                weight.fill(0)
                changed.append(key)
        require(len(changed) == 2 * config["num_hidden_layers"], "Ablation is missing expert weights")
        save_file(tensors, str(dest / "model.safetensors"))
        tree = benchmark.tree_manifest(dest)
        digest = benchmark.manifest_digest(tree)
        lock = root / (name + ".lock.json")
        write(lock, {"files": tree, "manifest_sha256": digest})
        fixtures[name] = {"path": str(dest), "lock": str(lock),
                          "lock_sha256": benchmark.sha256_file(lock), "manifest_sha256": digest,
                          "changed_expert_down_projections": sorted(changed)}
    write(root / "fixtures.json", fixtures)


def verify_configuration(model):
    from infinilm.moe_config import configure_moe_ep_backend

    def resolve(tp, dp, ep, backend):
        return configure_moe_ep_backend(tp, dp, ep, backend, str(model))

    expected = [
        ((1, 1, None, "auto"), ("disabled", 1)),
        ((2, 1, None, "auto"), ("local_allreduce", 2)),
        ((4, 1, 4, "local_all_reduce"), ("local_allreduce", 4)),
        ((2, 1, 2, "ag_rs"), ("allgather_reducescatter", 2)),
    ]
    validated = []
    for args, wanted in expected:
        result = resolve(*args)
        require(result == wanted, "Frozen EP mode selection changed")
        validated.append({"arguments": args, "result": result})
    for args, message in (
        ((2, 2, 2, "auto"), "True DP>1 MoE EP needs DP rank/group"),
        ((4, 1, 2, "local_allreduce"), "EP size must equal TP size"),
        ((2, 1, 2, "deepep"), "DeepEP MoE EP backend is reserved"),
    ):
        try:
            resolve(*args)
        except NotImplementedError as error:
            require(message in str(error), "Different EP rejection")
            validated.append({"arguments": args, "error": type(error).__name__, "message": str(error)})
        else:
            raise RuntimeError(f"Unsupported EP configuration was accepted: {args}")
    return validated


def read_logits(tensor, core):
    import numpy as np

    if tensor.dtype != core.bfloat16:
        values = np.ascontiguousarray(tensor.to_numpy())
        return values, values
    # The fixed Python Tensor.to_numpy() cannot represent BF16. Copy the
    # native bits as uint16 and widen exactly for numerical validation.
    cpu = tensor.to(core.device("cpu")).contiguous()
    bits = np.empty(cpu.shape, dtype=np.uint16)
    ctypes.memmove(bits.ctypes.data, cpu.data_ptr(), bits.nbytes)
    return (bits.astype(np.uint32) << 16).view(np.float32), bits


def sampled_rows(values, offsets, batch, vocab):
    require(values.ndim >= 2 and values.shape[-1] == vocab, "Unexpected logits shape")
    rows = values.reshape(-1, vocab)
    if rows.shape[0] == batch:
        return rows
    require(len(offsets) == batch + 1 and offsets[0] == 0 and offsets[-1] == rows.shape[0]
            and all(a < b for a, b in zip(offsets, offsets[1:])), "Logits and sampling offsets differ")
    return rows[[n - 1 for n in offsets[1:]]]


def request_prompt_rows(config, length, batch):
    return [[11 + (i * 7 + row * 157) % (config["vocab_size"] - 11)
             for i in range(length)] for row in range(batch)]


def verify_execution_mode(report, graph):
    require(report.get("mode") in {"eager", "device_graph", "mixed_graph", "host_replay"}
            and (graph or report["mode"] == "eager"), f"Unexpected execution mode: {report}")


def run_requests(engine, cache, core, benchmark, config, graph, workloads=WORKLOADS):
    import numpy as np

    collected = []
    for length, batch, decode in workloads:
        engine.reset_cache(cache(batch))
        values = core.from_list(request_prompt_rows(config, length, batch), dtype=core.int64)
        _, series = benchmark.request_inputs(core, {
            "batch_size": batch, "decode_tokens": decode, "prompt_token_ids": [1] * length,
        })
        observations = []
        for metadata in series:
            output = engine.forward_raw(input_ids=values, **metadata)
            logits, native = read_logits(output["logits"], core)
            offsets = metadata["input_offsets"].to_numpy().tolist()
            sampled = sampled_rows(logits, offsets, batch, config["vocab_size"])
            tokens = output["output_ids"].to_numpy().reshape(-1)
            require(np.all(np.isfinite(logits)) and tokens.size == batch
                    and np.array_equal(np.argmax(sampled, axis=-1), tokens), "Incorrect or nonfinite output")
            raw = dict(output["execution_report"])
            verify_execution_mode(raw, graph)
            observations.append({
                "tokens": tokens.tolist(), "logits_sha256": hashlib.sha256(native.tobytes()).hexdigest(),
                "shape": list(logits.shape), "dtype": str(output["logits"].dtype), "execution": raw,
            })
            values = output["output_ids"].view([batch, 1])
        collected.append({"batch": batch, "prompt_length": length, "steps": observations})
    return collected


def run_recurrent_requests(engine, cache, core, native, config, graph, workloads=WORKLOADS):
    # The fixed forward_raw signature cannot carry recurrent state indices.
    # Use the same installed binding and paged input protocol as the packed-state tests.
    from validate_lm_packed_states import BLOCK_SIZE, make_input, record

    collected = []
    for length, batch, decode in workloads:
        require(0 < length <= length + decode <= BLOCK_SIZE and batch > 0,
                "Recurrent expert-parallel fixture must fit one KV page per request")
        engine.reset_cache(cache(batch))
        rows = list(range(1, batch + 1))
        pages = [(page,) for page in range(batch)]
        past = [0] * batch
        chunks = request_prompt_rows(config, length, batch)
        steps = []
        for step in range(decode + 1):
            initial = [0] * batch if step == 0 else rows
            inputs, offsets = make_input(core, native, chunks, past, engine.position_id_axes,
                                         pages, (initial, rows))
            result = record(core, native, engine, inputs, offsets, config["vocab_size"])
            verify_execution_mode(result["execution"], graph)
            steps.append({
                "tokens": result["tokens"], "logits_sha256": result["sha256"],
                "shape": result["shape"], "dtype": result["dtype"], "execution": result["execution"],
                "initial_state_rows": initial, "final_state_rows": rows,
            })
            past = [n + len(chunk) for n, chunk in zip(past, chunks)]
            chunks = [[token] for token in result["tokens"]]
        collected.append({"batch": batch, "prompt_length": length, "steps": steps})
    return collected


def qwen3_moe_ep_weight_mismatch(config, tp):
    """Describe the fixed Qwen3-MoE TP-only allocation passed to the EP runner."""
    experts = config["num_experts"]
    intermediate = config["moe_intermediate_size"]
    hidden = config["hidden_size"]
    require(config["model_type"] == "qwen3_moe" and tp > 1 and experts % tp == 0
            and intermediate % tp == 0, "Invalid Qwen3-MoE EP rejection case")
    expected = [experts // tp, 2 * intermediate, hidden]
    actual = [experts, 2 * (intermediate // tp), hidden]
    return f"MoE fused dense core packed weight shape mismatch for w13: expected {expected}, got {actual}"


def is_graph_weight_rejection(error, message, installed_site):
    # Graph preparation in the fixed wheel can run a forward during weight
    # finalization. Never classify an I/O or earlier load failure as this route.
    engine = installed_site / "infinilm" / "infer_engine.py"
    return message is not None and str(error) == message and any(
        frame.name == "process_weights_after_loading" and Path(frame.filename) == engine
        for frame in traceback.extract_tb(error.__traceback__)
    )


def execute(job, benchmark):
    item = job["fixture"]
    model, lock = Path(item["path"]), Path(item["lock"])
    require(benchmark.sha256_file(lock) == item["lock_sha256"]
            and model_identity(model, lock, benchmark) == item["manifest_sha256"], "Model identity changed")
    config = read(model / "config.json")
    manifest = job["manifest"]
    site = Path(manifest["root"])
    benchmark.verify_wheel_tree(site, manifest)
    sys.path.insert(0, str(site))
    from infinilm import _core as core
    from infinilm.cache.cache import PagedKVCacheConfig, StaticKVCacheConfig
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import InferEngine
    from infinilm.modeling_utils import load_model_state_dict_by_file

    runtime = job["runtime"]
    loaded = benchmark.loaded_identity(site, manifest["native_files"])
    verify_nccl_mapping(loaded, runtime["nccl_library"], runtime["nccl_sha256"])
    preflight = job.get("preflight", False)
    recurrent = not preflight and config["model_type"] == "qwen3_next"

    def cache(batch):
        if recurrent:
            from validate_lm_packed_states import BLOCK_SIZE, NUM_BLOCKS

            return PagedKVCacheConfig(num_blocks=NUM_BLOCKS, block_size=BLOCK_SIZE, max_batch_size=batch)
        return StaticKVCacheConfig(max_batch_size=batch, max_cache_len=256)

    tp = 1 if preflight else job["tp"]
    backend = "local_allreduce" if preflight else job["backend"]
    ep = tp if backend in EP_BACKENDS else 1
    rejection = None
    if job.get("expect_qwen3_moe_ep_weight_rejection"):
        require(not preflight and ep == tp and ep > 1, "Expected a device EP experiment")
        rejection = qwen3_moe_ep_weight_mismatch(config, tp)
    options = {"device": core.device("cpu" if preflight else "cuda", 0),
               "distributed_config": DistConfig(tp, moe_ep_backend=backend, moe_ep_size=ep),
               "cache_config": cache(3), "enable_graph_compiling": job["graph"] and not preflight,
               "attention_backend": "paged-attn" if recurrent else "default", "weight_load_mode": "sync"}
    inspect.signature(InferEngine).bind(str(model), **options)
    probes = verify_configuration(model) if preflight else []
    if not preflight:
        policy = benchmark.verify_pid_evidence(runtime, job["python"])
        identity = benchmark.parse_process_identity(Path("/proc/self/status").read_text(),
                                                    os.readlink("/proc/self/ns/pid"), os.getpid())
        benchmark.verify_worker_namespace(identity, policy)
    core.set_device(options["device"])
    engine = InferEngine(str(model), **options)
    ops = loaded["project"]["infinilm/_lib/libinfiniops.so"]
    observed = []

    def inspect_placement():
        keys = engine.state_dict()
        require(len(keys) == tp, "Model did not load every rank")
        return expert_placement(keys, config["num_hidden_layers"], config["num_experts"],
                                "disabled" if rejection else backend)

    def record_rejection(stage, error, placement):
        return {"status": "QWEN3_MOE_EP_WEIGHT_SHAPE_REJECTED", "stage": stage,
                "tp": tp, "ep": ep, "backend": backend, "tp_weight_placement": placement,
                "error_class": type(error).__name__, "message": str(error),
                "gpu_observations": observed, "ops": ops}

    try:
        load_model_state_dict_by_file(engine, str(model), dtype=engine.dtype)
    except RuntimeError as error:
        if not job["graph"] or not is_graph_weight_rejection(error, rejection, site):
            raise
        # After failed Graph finalization, state_dict may rethrow the same worker
        # error. The exact exception records the shape mismatch; placement is unobserved.
        benchmark.observe_devices(runtime["visible_devices"], job["gpu_identity"], os.getpid(),
                                  "expert_graph_weight_finalization_rejected", observed)
        return record_rejection("graph_weight_finalization", error, None)
    placement = inspect_placement()
    if preflight:
        return {"status": "EP_CONTROL_PLANE_AND_NATIVE_WEIGHT_LOAD_VERIFIED",
                "configuration": probes, "native_weight_keys": placement, "ops": ops}
    benchmark.observe_devices(runtime["visible_devices"], job["gpu_identity"], os.getpid(), "expert_loaded", observed)
    try:
        if recurrent:
            from infinilm.lib import _infinilm

            results = run_recurrent_requests(engine, cache, core, _infinilm.InferEngine, config, job["graph"])
        else:
            results = run_requests(engine, cache, core, benchmark, config, job["graph"])
    except RuntimeError as error:
        if job["graph"] or rejection is None or str(error) != rejection:
            raise
        return record_rejection("forward", error, placement)
    require(rejection is None, "Qwen3-MoE forward accepted the EP request")
    benchmark.observe_devices(runtime["visible_devices"], job["gpu_identity"], os.getpid(), "expert_outputs", observed)
    return {"status": "MOE_EP_RESULT_RECORDED", "tp": tp, "ep": ep, "backend": backend,
            "placement": placement, "results": results, "gpu_observations": observed, "ops": ops}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path)
    args = parser.parse_args()
    job = read(args.job)
    benchmark = load_benchmark(Path(job["runner"]))
    if job.get("prepare"):
        prepare(job, benchmark)
    else:
        write(Path(job["report"]), execute(job, benchmark))


if __name__ == "__main__":
    main()
