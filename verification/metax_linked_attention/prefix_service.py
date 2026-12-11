"""Record prefix reuse and actual execution modes in the fixed MetaX service."""

import argparse
import asyncio
from collections import Counter
from contextlib import aclosing
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys


BLOCK_SIZE = 256
PROMPT_LENGTH = 2 * BLOCK_SIZE + 1
TOKENS = 12
CARD_PCI = "0000:08:00.0"
PREFIX_DEPTHS = {
    "cold": 0,
    "warm_512": 512,
    "changed_second_block": 256,
    "changed_first_block": 0,
    "warm_512_again": 512,
}


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def verify_stack(site, expected, vendor):
    from probe_metax_lm_checkpoint import verify_import

    project = verify_import(site)
    require(project == expected, "InfiniLM wheel library identity differs")
    rows = [line.split(maxsplit=5) for line in Path("/proc/self/maps").read_text().splitlines()]
    paths = {Path(row[5]).resolve() for row in rows
             if len(row) == 6 and row[5].startswith("/") and not row[5].endswith(" (deleted)")}
    maca = Path("/opt/maca/lib/libmcruntime.so").resolve(strict=True)
    flash = vendor.resolve(strict=True)
    require({path for path in paths if path.name.startswith("libmcruntime.so")} == {maca},
            "unexpected MACA runtime mapping")
    require({path for path in paths if path.name.startswith("flash_attn_2_cuda")} == {flash},
            "unexpected linked FlashAttention mapping")
    return {"project": project, "maca": {"path": str(maca), "sha256": sha256(maca)},
            "flash": {"path": str(flash), "sha256": sha256(flash)}}


async def exercise(args):
    import torch
    from validate_lm_moe_ep import model_identity
    import benchmark_lm as benchmark

    require(os.environ.get("PYTHONNOUSERSITE") == "1", "service worker must use the frozen Python environment")
    require(torch.__version__ == "2.6.0+metax3.5.3.9" and torch._C._GLIBCXX_USE_CXX11_ABI,
            "unexpected Torch build")
    torch.set_num_threads(1)
    runtime = ctypes.CDLL("/opt/maca/lib/libmcruntime.so")
    runtime.mcDeviceGetPCIBusId.argtypes = (ctypes.c_char_p, ctypes.c_int, ctypes.c_int)
    runtime.mcDeviceGetPCIBusId.restype = ctypes.c_int
    bus_id = ctypes.create_string_buffer(64)
    require(runtime.mcDeviceGetPCIBusId(bus_id, len(bus_id), 0) == 0
            and bus_id.value.decode() == CARD_PCI and torch.cuda.get_device_name(0) == "MetaX C500",
            "logical device is outside the admitted C500")
    torch.cuda.set_device(0)

    manifest = model_identity(args.model, args.model_lock, benchmark)
    require(manifest == "23c4dcaba31a9da67809aba2ab74b05a9e8a832e3cbad4144e024e399d50fd78", "wrong model")
    sys.path.insert(0, str(args.site))
    from infinilm.lib import _infinilm
    from infinilm.llm.llm import AsyncLLMEngine
    from infinilm.llm.request import FinishReason
    from infinilm.llm.sampling_params import SamplingParams

    expected = {
        "libinfiniops.so": args.ops_sha,
        "libinfinilm_runtime.so": args.lm_runtime_sha,
        "libinfinirt.so": "f6817c5f3e1b698391d37e9725498f0af9ff04e0a344e99a2ee63105e1714220",
        "libinfiniccl.so": "e9bd8a7041c52637bfdfc77cc2b045061d301235aed027b10bf43f56ce513b3d",
    }
    engine = AsyncLLMEngine(
        model_path=str(args.model), device="metax", dtype="bfloat16", cache_type="paged",
        max_batch_size=1, max_tokens=TOKENS, num_blocks=16, block_size=BLOCK_SIZE,
        attn_backend="paged-attn", weight_load_mode="sync", enable_graph=True,
        enable_prefix_caching=True,
    )
    scheduler = engine.engine.scheduler
    processor = engine.engine.model_runner.processor
    native_class = _infinilm.InferEngine
    original_schedule = scheduler.schedule
    original_build = processor.build_model_inputs
    original_forward = native_class.forward
    scheduled = []
    submitted = []
    executed = []

    def trace_schedule():
        batch = original_schedule()
        if batch is not None and batch.scheduled_requests:
            require(len(batch.scheduled_requests) == 1, "probe cases must submit one request at a time")
            request = batch.scheduled_requests[0]
            scheduled.append({"id": request.request_id, "prefill": batch.is_prefill,
                              "cached_tokens": request.num_local_cached_tokens})
        return batch

    def trace_inputs(*arguments, **options):
        result = original_build(*arguments, **options)
        submitted.append({
            "past_tokens": result["past_kv_lengths"].to_numpy().reshape(-1).tolist(),
            "positions": result["position_ids"].to_numpy().reshape(-1).tolist(),
            "sent_tokens": result["input_ids"].to_numpy().reshape(-1).tolist(),
        })
        return result

    def trace_forward(native, *arguments, **options):
        result = original_forward(native, *arguments, **options)
        executed.append(dict(result.execution_report))
        return result

    async def drain():
        for _ in range(150):
            stats = scheduler.get_cache_stats()
            if not scheduler._active_requests and not scheduler.pending_free_blocks:
                require(stats["usable_blocks"] == stats["num_blocks"] == 16,
                        "completed stream did not restore usable page capacity")
                return stats
            await asyncio.sleep(0.02)
        raise RuntimeError("active requests or pending page frees survived stream completion")

    prompt = [301 + i % 79 for i in range(PROMPT_LENGTH)]
    second_block_changed = prompt.copy()
    second_block_changed[BLOCK_SIZE] += 79
    first_block_changed = prompt.copy()
    first_block_changed[0] += 79
    prompts = dict(zip(PREFIX_DEPTHS,
                       (prompt, prompt, second_block_changed, first_block_changed, prompt),
                       strict=True))
    results = {}
    try:
        stack = verify_stack(args.site, expected, args.vendor)
        scheduler.schedule = trace_schedule
        processor.build_model_inputs = trace_inputs
        native_class.forward = trace_forward
        engine.start()
        for name, tokens in prompts.items():
            start = len(scheduled)
            options = SamplingParams(max_tokens=TOKENS, top_k=1, top_p=1.0,
                                     temperature=1.0, seed=123, ignore_eos=True)
            req = engine.add_request(messages=None, prompt_token_ids=tokens,
                                     sampling_params=options, request_id=name)
            emitted = []
            finish = None
            async with aclosing(engine.stream_request(req, timeout=20, request_timeout=100)) as stream:
                async for output in stream:
                    require(output.request_id == name and finish is None,
                            "stream emitted after terminal or for the wrong request")
                    if output.token_id >= 0:
                        emitted.append(output.token_id)
                    if output.finished:
                        finish = output.finish_reason
            require(len(emitted) == TOKENS and finish == FinishReason.LENGTH,
                    f"{name} did not emit the entire token sequence")
            require(all(isinstance(token, int) and 0 <= token < 151936 for token in emitted),
                    f"{name} emitted invalid vocabulary indices")
            stats = await drain()
            steps = list(zip(scheduled[start:], submitted[start:], executed[start:], strict=True))
            prefill = [(schedule, input_data) for schedule, input_data, _ in steps if schedule["prefill"]]
            require(len(prefill) == 1 and len(steps) == TOKENS
                    and all(schedule["id"] == name for schedule, _, _ in steps),
                    f"{name} lacks one prefill and {TOKENS - 1} native decode steps")
            schedule, input_data = prefill[0]
            hit = PREFIX_DEPTHS[name]
            require(schedule["cached_tokens"] == hit and input_data["past_tokens"] == [hit]
                    and input_data["positions"] == list(range(hit, PROMPT_LENGTH))
                    and input_data["sent_tokens"] == tokens[hit:],
                    f"{name} expected a {hit}-token hit in both scheduler and native input; observed "
                    f"{schedule['cached_tokens']} and {input_data['past_tokens']}")
            results[name] = {"tokens": emitted, "finish_reason": finish.value, "cached_tokens": hit,
                             "prefill_tokens_submitted": len(input_data["sent_tokens"]),
                             "cache_after_drain": stats, "execution": [step[2] for step in steps]}
        require(engine.is_healthy() and verify_stack(args.site, expected, args.vendor) == stack,
                "service health or loaded library identity changed")
    finally:
        try:
            engine.stop()
        finally:
            native_class.forward = original_forward
            processor.build_model_inputs = original_build
            scheduler.schedule = original_schedule
    return {"status": "COMPLETED", "wheel": str(args.site), "model_manifest": manifest,
            "graph_requested": True, "device_pci": CARD_PCI, "stack": stack, "requests": results}


def compare(args):
    baseline, candidate = (json.loads(path.read_text()) for path in (args.baseline, args.candidate))
    for record in (baseline, candidate):
        require(record["status"] == "COMPLETED" and record["graph_requested"]
                and record["device_pci"] == CARD_PCI and len(record["requests"]) == len(PREFIX_DEPTHS),
                "missing terminal Graph-requested service evidence")
    require(baseline["model_manifest"] == candidate["model_manifest"], "model identity differs")
    require(baseline["stack"]["maca"] == candidate["stack"]["maca"]
            and baseline["stack"]["flash"] == candidate["stack"]["flash"],
            "MACA or linked FlashAttention mapping differs")
    for library in ("libinfinirt.so", "libinfiniccl.so"):
        require(baseline["stack"]["project"][library] == candidate["stack"]["project"][library],
                f"{library} differs")
    require(baseline["requests"] == candidate["requests"],
            "tokens, prefix reuse, mode or post-request cache capacity differs")
    requests = candidate["requests"]
    reports = [report for name in PREFIX_DEPTHS for report in requests[name]["execution"]]
    return {"status": "METAX_FIXED_ASYNC_PREFIX_GRAPH_REQUESTS_MATCH",
            "prefix_hit_lengths": {name: requests[name]["cached_tokens"] for name in PREFIX_DEPTHS},
            "prefill_token_counts": {name: requests[name]["prefill_tokens_submitted"] for name in PREFIX_DEPTHS},
            "token_ids_compared": sum(len(r["tokens"]) for r in requests.values()),
            "execution_modes": dict(Counter(report["mode"] for report in reports)),
            "fallback_reasons": dict(Counter(report["fallback_reason"] for report in reports)),
            "device_graph_segments": sum(report["device_graph_segments"] for report in reports),
            "baseline_report_sha256": sha256(args.baseline),
            "candidate_report_sha256": sha256(args.candidate),
            "performance_measured": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    worker = sub.add_parser("worker")
    for name in ("site", "model", "model-lock", "vendor"):
        worker.add_argument("--" + name, type=Path, required=True)
    for name in ("ops-sha", "lm-runtime-sha"):
        worker.add_argument("--" + name, required=True)
    comparator = sub.add_parser("compare")
    comparator.add_argument("baseline", type=Path)
    comparator.add_argument("candidate", type=Path)
    for command in (worker, comparator):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = asyncio.run(exercise(args)) if args.command == "worker" else compare(args)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
