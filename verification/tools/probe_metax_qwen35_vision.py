#!/usr/bin/env python3
"""Replay the fixed LM vision processor inputs on a native MACA wheel."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conformance.sources import manifest_digest, sha256_file, tree_manifest
from validate_lm_async_service import load_benchmark, read, require, write
from validate_lm_packed_states import compare_affected_rows
from validate_lm_qwen35_vision import BLOCK_SIZE, DECODE_STEPS, NUM_BLOCKS, exercise, make_requests


def export_requests(job, output):
    """Use a previously verified CPU environment and compare the exact preflight inputs."""
    import numpy as np

    require(job["preflight"], "Use the fixed host preflight job")
    host_report = Path(job["report"])
    host = read(host_report)
    require(host["status"] == "REAL_VISION_PREPROCESSOR_AND_CPU_WEIGHTS_VERIFIED",
            "The source wheel has no verified vision preflight")
    fixture = job["fixture"]
    lock, model = Path(fixture["lock"]), Path(fixture["path"])
    checkpoint = read(lock)
    require(sha256_file(lock) == fixture["lock_sha256"]
            and checkpoint["manifest_sha256"] == fixture["manifest_sha256"]
            and tree_manifest(model) == checkpoint["files"], "Publisher model changed")
    manifest = job["manifest"]
    wheel = Path(manifest["root"])
    load_benchmark(Path(job["runner"])).verify_wheel_tree(wheel, manifest)
    overlay_path = Path(job["overlay"])
    require(sha256_file(overlay_path) == job["overlay_sha256"], "Vision runtime receipt changed")
    overlay = read(overlay_path)
    require(overlay["status"] == "VISION_RUNTIME_OVERLAY_VERIFIED"
            and tree_manifest(Path(overlay["site"])) == overlay["files"],
            "Vision preprocessing environment changed")
    sys.path[:0] = [str(wheel), overlay["site"]]

    import torch
    from infinilm.processors.qwen3_5_processor import Qwen35Processor

    require(torch.version.cuda is None and Path(torch.__file__).is_relative_to(overlay["site"]),
            "Expected CPU image preprocessing")
    torch.set_num_threads(1)
    processor = Qwen35Processor(str(model))
    variants, arrays = {}, {}
    for variant, label in enumerate(("prompt_and_output", "one_image_changed")):
        requests, metadata = make_requests(processor, variant)
        require(metadata == host[label]["preprocessed"], "Original preprocessing output changed")
        records = []
        for index, req in enumerate(requests):
            fields = {}
            for name, tensor in req.processed_inputs.items():
                require(isinstance(tensor, torch.Tensor) and tensor.device.type == "cpu",
                        f"Unexpected non-CPU tensor in processed input: {name}")
                key = f"v{variant}_r{index}_{name}"
                fields[name] = key
                arrays[key] = tensor.detach().contiguous().numpy()
            records.append({"prompt": req.prompt, "fields": fields})
        variants[str(variant)] = {"metadata": metadata, "prefill": host[label]["prefill"],
                                  "requests": records}
    output.mkdir()
    np.savez_compressed(output / "inputs.npz", **arrays)
    write(output / "inputs.json", {
        "model_manifest_sha256": checkpoint["manifest_sha256"],
        "publisher_revision": checkpoint["publisher_revision"],
        "host_report_sha256": sha256_file(host_report),
        "arrays_sha256": sha256_file(output / "inputs.npz"),
        "variants": variants,
    })


def prepare_requests(record, arrays):
    import torch
    from infinilm.llm.request import InferenceRequest
    from infinilm.llm.sampling_params import SamplingParams

    requests = []
    metadata = record["metadata"]
    for index, (entry, request) in enumerate(zip(metadata, record["requests"], strict=True)):
        processed = {name: torch.from_numpy(arrays[key].copy())
                     for name, key in request["fields"].items()}
        require(processed["input_ids"].flatten().tolist() == entry["prompt_token_ids"],
                "Prepared input tokens changed")
        if entry["image_spans"]:
            pixels = processed["pixel_values"].numpy()
            require(list(pixels.shape) == entry["pixel_shape"]
                    and hashlib.sha256(pixels.tobytes()).hexdigest() == entry["pixel_sha256"]
                    and processed["image_grid_thw"].tolist() == entry["grid_thw"],
                    "Prepared image input changed")
        requests.append(InferenceRequest(
            request_id=f"request-{index}", prompt=request["prompt"],
            prompt_token_ids=entry["prompt_token_ids"],
            processed_inputs=processed, mm_token_index_mappings=entry["image_spans"],
            has_multimodal_inputs=bool(entry["image_spans"]),
            sampling_params=SamplingParams(max_tokens=DECODE_STEPS + 1, top_k=1, top_p=1.0,
                                          temperature=0.0, ignore_eos=True, seed=19),
        ))
    return requests, metadata


def probe(args):
    import numpy as np
    import torch
    from run_lm_model import mapped_libraries
    from run_small_lm import verify_wheel
    from small_lm_fixtures import import_lm

    require(torch.__version__ == "2.6.0+metax3.5.3.9"
            and torch._C._GLIBCXX_USE_CXX11_ABI and not torch.cuda.is_initialized(),
            "Unexpected MetaX Torch host")
    torch.set_num_threads(1)
    root = args.inputs
    require(sha256_file(root / "inputs.json") == args.inputs_sha256, "Input manifest changed")
    inputs = read(root / "inputs.json")
    require(sha256_file(root / "inputs.npz") == inputs["arrays_sha256"], "Input arrays changed")
    checkpoint = read(args.model_lock)
    model = Path(checkpoint["model_root"])
    require(checkpoint["publisher_revision"] == inputs["publisher_revision"]
            and checkpoint["manifest_sha256"] == inputs["model_manifest_sha256"]
            and tree_manifest(model) == checkpoint["files"]
            and manifest_digest(checkpoint["files"]) == inputs["model_manifest_sha256"],
            "Model is different from the original processor snapshot")
    frozen, before = verify_wheel(args.wheel, args.wheel_report)
    native_files = frozen["wheel"]["native_files"]
    require(native_files["infinilm/_lib/libinfiniops.so"] == args.ops_sha256,
            "Unexpected Ops in the selected wheel")

    core, _, DistConfig, Engine = import_lm(args.wheel)
    from infinilm.cache import PagedKVCacheConfig, StaticKVCacheConfig
    from infinilm.infer_engine import read_hf_config
    from infinilm.lib import _infinilm
    from infinilm.modeling_utils import load_model_state_dict_by_file
    from infinilm.processors.qwen3_5_processor import Qwen35Processor

    config = read_hf_config(str(model))
    require(config["model_type"] == "qwen3_5" and config.get("vision_config"),
            "Missing physical vision tower")
    if not args.preflight:
        from metax_device import verify_worker_placement
        from probe_metax_packed_states import verify_device

        verify_device(args.gpu, args.pci_bdf)
    target = core.device("cpu" if args.preflight else "metax", 0 if args.preflight else args.gpu)
    core.set_device(target)
    loaded = mapped_libraries(args.wheel, native_files, ("libmc", "libruntime_cu"))
    cache = PagedKVCacheConfig(num_blocks=NUM_BLOCKS, block_size=BLOCK_SIZE, max_batch_size=3)
    distribution = DistConfig(1) if args.preflight else DistConfig(tp_device_ids=[args.gpu])
    engine = Engine(str(model), device=target, distributed_config=distribution,
                    cache_config=StaticKVCacheConfig(3, 1024) if args.preflight else cache,
                    enable_graph_compiling=args.graph,
                    attention_backend="default" if args.preflight else "paged-attn",
                    weight_load_mode="sync")
    load_model_state_dict_by_file(engine, str(model), dtype=engine.dtype)
    if not args.preflight:
        placement = verify_worker_placement(args.gpu)
    rank, = engine.state_dict()
    vision_keys = sorted(name for name in rank if name.startswith("visual.") or ".visual." in name)
    require(len(vision_keys) == 153, "Official weights did not initialize all vision parameters")
    processor = Qwen35Processor(str(model))
    with np.load(root / "inputs.npz", allow_pickle=False) as arrays:
        def request_factory(_processor, variant):
            return prepare_requests(inputs["variants"][str(int(variant))], arrays)

        cases = {"original": False, "one_image_changed": True}
        if not args.preflight:
            cases["cache_reset"] = False
        results = {}
        for name, variant in cases.items():
            result = exercise(core, _infinilm.InferEngine, engine, cache, processor,
                              config["text_config"]["vocab_size"], args.preflight, variant,
                              request_factory)
            prefill = result["prefill"] if args.preflight else result["outputs"][0]["schedule"]
            require(prefill == inputs["variants"][str(int(variant))]["prefill"],
                    "Native LM rebuilt different image positions or ownership")
            results[name] = result
    if not args.preflight:
        original, changed, reset = (results[k] for k in ("original", "one_image_changed", "cache_reset"))
        compare_affected_rows(original["outputs"][0], changed["outputs"][0], {0})
        require(original == reset, "Vision execution changed after cache reset")
        require(verify_worker_placement(args.gpu) == placement, "MetaX worker placement changed during the probe")
    require(verify_wheel(args.wheel, args.wheel_report)[1] == before
            and mapped_libraries(args.wheel, native_files, ())["project"] == loaded["project"],
            "Wheel changed during the probe")
    report = {"status": "CPU_VISION_INPUTS_AND_WEIGHTS_VERIFIED" if args.preflight
              else "METAX_VISION_OUTPUTS_RECORDED", "wheel_sha256": frozen["wheel"]["wheel_sha256"],
              "ops_sha256": args.ops_sha256, "model_manifest_sha256": checkpoint["manifest_sha256"],
              "inputs_manifest_sha256": args.inputs_sha256, "vision_keys": len(vision_keys),
              "graph_requested": args.graph, "native_libraries": loaded, "cases": results}
    if not args.preflight:
        report["worker_device"] = placement
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    export = subcommands.add_parser("export")
    export.add_argument("--job", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    run = subcommands.add_parser("probe")
    for name in ("inputs", "model-lock", "wheel", "wheel-report"):
        run.add_argument("--" + name, type=Path, required=True)
    for name in ("inputs-sha256", "ops-sha256", "pci-bdf"):
        run.add_argument("--" + name, required=True)
    run.add_argument("--gpu", type=int, required=True)
    run.add_argument("--graph", action="store_true")
    run.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.command == "export":
        export_requests(read(args.job), args.output)
    else:
        print(json.dumps(probe(args), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
