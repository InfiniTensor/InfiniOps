#!/usr/bin/env python3
"""Run a locked publisher checkpoint through an installed fixed InfiniLM wheel."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter_ns

import benchmark_lm as benchmark
from probe_metax_lm_checkpoint import (
    SCREEN_WARMUP_REQUESTS,
    verify_cambricon_device,
    verify_import,
)
from validate_lm_moe_ep import model_identity, request_prompt_rows, run_requests

WORKLOADS = ((17, 1, 16), (129, 3, 16))
EXTENDED_CONTEXT_WORKLOADS = ((513, 1, 16), (385, 3, 16))


def verify_ascend_device(index, pci_bdf):
    if any(name in os.environ for name in ("ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES")):
        raise ValueError("Ascend probe requires physical device numbering")
    if not re.fullmatch(r"[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]", pci_bdf):
        raise ValueError("Expected the full PCI address of the admitted Ascend device")

    mapping = subprocess.run(["npu-smi", "info", "-m"], check=True, capture_output=True,
                             text=True, timeout=15).stdout
    selected = []
    for line in mapping.splitlines():
        fields = line.split()
        if fields[:2] == [str(index), "0"] and fields[3:] == ["Ascend", "910B2C"]:
            selected.append(fields[2])
    if selected != [str(index)]:
        raise ValueError("Ascend physical card and CANN logical index differ")

    inventory = subprocess.run(["npu-smi", "info"], check=True, capture_output=True,
                               text=True, timeout=15).stdout.splitlines()
    addresses = []
    for row, chip in zip(inventory, inventory[1:]):
        fields = row.split("|")
        chip_fields = chip.split("|")
        if (len(fields) >= 4 and len(chip_fields) >= 4
                and fields[1].split() == [str(index), "910B2C"]
                and fields[2].strip() == "OK"):
            addresses.append(chip_fields[2].strip().lower())
    if addresses != [pci_bdf.lower()]:
        raise ValueError("Ascend inventory does not contain the admitted healthy PCI device")


def screen_latency(engine, cache, core, config, validated, repeats, *, observe=None):
    """Measure the same static-cache workloads without logit readback in the interval."""
    results = []
    for request in validated:
        length = request["prompt_length"]
        batch = request["batch"]
        decode = len(request["steps"]) - 1
        prompt_rows = request_prompt_rows(config, length, batch)
        token_reference = [item["tokens"] for item in request["steps"]]
        report_reference = [item["execution"] for item in request["steps"]]
        samples = []
        for index in range(SCREEN_WARMUP_REQUESTS + repeats):
            if observe is not None and index == SCREEN_WARMUP_REQUESTS:
                observe((length, batch, decode), 0)
            core.sync_device()
            start = perf_counter_ns()
            engine.reset_cache(cache(batch))
            core.sync_device()
            reset_ns = perf_counter_ns() - start
            _, metadata = benchmark.request_inputs(core, {
                "batch_size": batch, "decode_tokens": decode, "prompt_token_ids": prompt_rows[0],
            })
            prompt = core.from_list(prompt_rows, dtype=core.int64)
            durations, output_ids, reports = benchmark.timed_request(
                engine, prompt, metadata, core.sync_device, batch_size=batch,
            )
            if len({output.data_ptr() for output in output_ids}) != len(output_ids):
                raise ValueError("Temporary token outputs share storage across steps")
            if [output.to_numpy().reshape(-1).tolist() for output in output_ids] != token_reference:
                raise ValueError("Timed request changed the validated tokens")
            if [dict(report) for report in reports] != report_reference:
                raise ValueError("Timed request changed the validated execution route")
            samples.append({"warmup": index < SCREEN_WARMUP_REQUESTS, "reset_ns": reset_ns, **durations})
            if observe is not None and index >= SCREEN_WARMUP_REQUESTS:
                observe((length, batch, decode), index + 1 - SCREEN_WARMUP_REQUESTS)
        results.append({"batch": batch, "prompt_length": length, "decode_steps": decode,
                        "samples": samples})
    return results


def run(args):
    tp_devices = [args.gpu, *args.tp_peer_gpu]
    if args.device == "cambricon":
        verify_cambricon_device(args.cambricon_pci_bdf)
    elif args.device == "ascend":
        verify_ascend_device(args.gpu, args.ascend_pci_bdf)
    else:
        import torch

        if torch.__version__ != "2.6.0+metax3.5.3.9" or not torch._C._GLIBCXX_USE_CXX11_ABI:
            raise ValueError("Unexpected vendor Torch environment")
        torch.set_num_threads(1)
        if args.device == "metax":
            torch.cuda.set_device(args.gpu)
            if any(torch.cuda.get_device_name(index) != "MetaX C500" for index in tp_devices):
                raise ValueError("Every selected device must be a MetaX C500")

    manifest = model_identity(args.model, args.lock, benchmark)
    sys.path.insert(0, str(args.site))
    from infinilm import _core as core
    from infinilm.cache.cache import StaticKVCacheConfig
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import InferEngine, read_hf_config
    from infinilm.modeling_utils import load_model_state_dict_by_file
    from tokenizers import Tokenizer

    libraries = verify_import(args.site)
    if args.device == "ascend":
        expected = json.loads(args.ascend_libraries_lock.read_text(encoding="utf-8"))
        if libraries != expected:
            raise ValueError("Ascend mapped libraries differ from the fixed wheel")
        print("ASCEND_PINNED_INPUTS " + json.dumps({
            "libraries": libraries, "pci_bdf": args.ascend_pci_bdf.lower(),
            "model_manifest": manifest, "model_lock_sha256": benchmark.sha256_file(args.lock),
        }), flush=True)
    config = read_hf_config(str(args.model))
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    tokens = tokenizer.encode("InfiniLM inference verification. 中文测试。").ids
    if not tokens or not all(0 <= token < config["vocab_size"] for token in tokens):
        raise ValueError("Publisher tokenizer returned tokens outside the vocabulary")
    device = core.device(args.device, args.gpu)
    core.set_device(device)

    workloads = EXTENDED_CONTEXT_WORKLOADS if args.extended_context else WORKLOADS
    capacity = 1024 if args.extended_context else 256

    def cache(batch):
        return StaticKVCacheConfig(max_batch_size=batch, max_cache_len=capacity)

    print("CREATE_ENGINE", flush=True)
    engine = InferEngine(str(args.model), device=device,
                         distributed_config=DistConfig(tp_device_ids=tp_devices),
                         cache_config=cache(3), enable_graph_compiling=args.graph,
                         attention_backend="default", weight_load_mode="sync")
    print("LOAD_PUBLISHED_WEIGHTS", flush=True)
    load_model_state_dict_by_file(engine, str(args.model), dtype=engine.dtype)
    result = {
        "status": "PUBLISHED_WEIGHTS_LOADED",
        "device": args.device, "gpu": args.gpu, "graph_requested": args.graph,
        "libraries": libraries, "model_manifest": manifest,
        "model_lock_sha256": benchmark.sha256_file(args.lock),
        "tokenizer_ids": tokens, "model_dtype": str(engine.dtype),
    }
    if args.tp_peer_gpu:
        result["tp_device_ids"] = tp_devices
    if args.extended_context:
        result["cache_length"] = capacity
    if args.device != "cpu":
        print("RUN_REQUESTS", flush=True)
        result["requests"] = run_requests(engine, cache, core, benchmark, config, args.graph, workloads)
        if args.screen_requests:
            print("SCREEN_LATENCY", flush=True)
            result["latency_screen"] = screen_latency(
                engine, cache, core, config, result["requests"], args.screen_requests,
            )
        result["status"] = "PUBLISHED_REQUESTS_COMPLETED"
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--lock", required=True, type=Path)
    parser.add_argument("--device", choices=("metax", "cambricon", "ascend", "cpu"), required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--cambricon-pci-bdf",
                        help="PCI address of the admitted MLU exposed as logical device 0")
    parser.add_argument("--ascend-pci-bdf", help="PCI address of the admitted single Ascend device")
    parser.add_argument("--ascend-libraries-lock", type=Path,
                        help="SHA-256 map of the fixed Ascend wheel's native libraries")
    parser.add_argument("--tp-peer-gpu", type=int, action="append", default=[],
                        help="Add a physical C500 index to the tensor-parallel group")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--extended-context", action="store_true",
                        help="Use 513- and 385-token prefills with a 1024-token static cache")
    parser.add_argument("--screen-requests", type=int, default=0)
    args = parser.parse_args()
    tp_devices = [args.gpu, *args.tp_peer_gpu]
    if min(tp_devices) < 0 or len(set(tp_devices)) != len(tp_devices):
        parser.error("device indices must be distinct and nonnegative")
    if not 0 <= args.screen_requests <= 100:
        parser.error("--screen-requests must be between 0 and 100")
    if args.device == "cpu" and (args.gpu != 0 or args.graph or args.screen_requests or args.tp_peer_gpu):
        parser.error("CPU preflight uses logical index 0 with Graph and timing disabled")
    if args.device == "cpu" and args.extended_context:
        parser.error("extended context runs require an accelerator")
    if args.device == "cambricon" and (
        args.gpu != 0 or not args.cambricon_pci_bdf or args.tp_peer_gpu
    ):
        parser.error("Cambricon requires one admitted MLU exposed as logical device 0")
    if args.device == "ascend" and (
        not args.ascend_pci_bdf or not args.ascend_libraries_lock or args.tp_peer_gpu
    ):
        parser.error("Ascend requires one admitted physical NPU and a fixed wheel library lock")
    if args.tp_peer_gpu and args.screen_requests:
        parser.error("latency screening requires single-device synchronization")
    run(args)
