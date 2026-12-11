"""Compare live and queued cancellation on two fixed C500 InfiniLM wheels."""

import argparse
import asyncio
from collections import Counter
from contextlib import aclosing
import ctypes
import json
from pathlib import Path
import sys
import threading

from prefix_service import BLOCK_SIZE, CARD_PCI, require, sha256, verify_stack


PAGE_COUNT = 16
NEW_TOKENS = 12
LONG_LIMIT = 128
STREAM_OPTIONS = {"timeout": 20, "request_timeout": 100}
LENGTHS = {"active": 513, "queued": 257, "peer": 17}


async def exercise(args):
    import torch
    import benchmark_lm as benchmark
    from validate_lm_moe_ep import model_identity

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
    require(manifest == "23c4dcaba31a9da67809aba2ab74b05a9e8a832e3cbad4144e024e399d50fd78",
            "wrong Qwen3-0.6B model")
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
        max_batch_size=1, max_tokens=LONG_LIMIT, num_blocks=PAGE_COUNT, block_size=BLOCK_SIZE,
        attn_backend="paged-attn", weight_load_mode="sync", enable_graph=True,
        enable_prefix_caching=False,
    )
    scheduler = engine.engine.scheduler
    native_class = _infinilm.InferEngine
    original_schedule = scheduler.schedule
    original_forward = native_class.forward
    original_drain = engine._drain_abort_queue
    armed = threading.Event()
    held = threading.Event()
    release = threading.Event()
    scheduled = []
    forwards = []
    cache_drains = {}

    def observe_schedule():
        batch = original_schedule()
        if batch is not None and batch.scheduled_requests:
            require(len(batch.scheduled_requests) == 1, "expected a single scheduled request")
            req = batch.scheduled_requests[0]
            scheduled.append({"request_id": req.request_id, "prefill": batch.is_prefill,
                              "pages": list(req.block_table)})
        return batch

    def observe_forward(native, *arguments, **options):
        result = original_forward(native, *arguments, **options)
        require(len(forwards) + 1 == len(scheduled), "missing scheduler or native-forward observation")
        forwards.append(dict(result.execution_report))
        return result

    def wait_before_draining_abort_queue():
        # Wait at the actual abort-queue boundary, after the active request's
        # first step has published a token. Leave all scheduler and abort logic
        # to the original service methods.
        if armed.is_set() and forwards and scheduled[-1]["request_id"] == "active":
            require(scheduled[-1]["prefill"], "missed the active request's first step")
            armed.clear()
            held.set()
            require(release.wait(20), "test did not release the observed service boundary")
        return original_drain()

    async def drain(label):
        for _ in range(150):
            stats = scheduler.get_cache_stats()
            if (not scheduler._active_requests and not scheduler.pending_free_blocks
                    and scheduler.waiting_queue.sync_q.empty() and scheduler.running_queue.sync_q.empty()):
                # The original allocator releases references immediately and
                # recycles unreferenced pages lazily when capacity is needed.
                require(stats["usable_blocks"] == PAGE_COUNT
                        and stats["num_free_blocks"] + stats["num_used_blocks"] == PAGE_COUNT
                        and all(page.ref_count == 0 for page in scheduler.cache_manager.blocks),
                        f"{label} retained live physical KV pages: {stats}")
                cache_drains[label] = stats
                return
            await asyncio.sleep(0.02)
        raise RuntimeError(f"{label} retained scheduler work after terminal output")

    def submit(kind, request_id, limit):
        offset = tuple(LENGTHS).index(kind) * 13
        tokens = [123 + (position + offset) % 79 for position in range(LENGTHS[kind])]
        sampling = SamplingParams(max_tokens=limit, top_k=1, top_p=1.0, temperature=1.0,
                                  seed=123, ignore_eos=True)
        return engine.add_request(messages=None, prompt_token_ids=tokens,
                                  sampling_params=sampling, request_id=request_id)

    async def consume(stream, request_id, first=None):
        emitted = [] if first is None else [first]
        terminal = None
        async for output in stream:
            require(output.request_id == request_id and terminal is None, "unexpected stream identity or terminal")
            if output.token_id >= 0:
                emitted.append(output.token_id)
            if output.finished:
                terminal = output.finish_reason
        require(terminal is not None, "stream ended without a terminal item")
        require(all(isinstance(token, int) and 0 <= token < 151936 for token in emitted),
                "out-of-range token streamed")
        return {"tokens": emitted, "finish_reason": terminal.value}

    async def collect(req):
        async with aclosing(engine.stream_request(req, **STREAM_OPTIONS)) as stream:
            return await consume(stream, req.request_id)

    async def complete(kind, request_id):
        start = len(forwards)
        result = await collect(submit(kind, request_id, NEW_TOKENS))
        require(len(result["tokens"]) == NEW_TOKENS and result["finish_reason"] == FinishReason.LENGTH.value,
                f"{request_id} did not finish by length")
        await drain(request_id)
        require(len(forwards) - start == NEW_TOKENS, f"{request_id} missed native generation steps")
        return result

    try:
        stack = verify_stack(args.site, expected, args.vendor)
        native_class.forward = observe_forward
        scheduler.schedule = observe_schedule
        engine._drain_abort_queue = wait_before_draining_abort_queue
        engine.start()
        await drain("initial")
        references = {kind: await complete(kind, f"reference-{kind}") for kind in LENGTHS}
        start = len(forwards)
        armed.set()
        active = submit("active", "active", LONG_LIMIT)
        async with aclosing(engine.stream_request(active, **STREAM_OPTIONS)) as stream:
            first = await anext(stream)
            require(first.request_id == "active" and first.token_id >= 0 and not first.finished,
                    "first output is not an active token")
            require(await asyncio.to_thread(held.wait, 15),
                    "could not observe the abort boundary after the first token")
            queued = submit("queued", "queued", LONG_LIMIT)
            peer = submit("peer", "peer", NEW_TOKENS)
            require(not active.is_finished() and scheduler._active_requests.get("active") is active
                    and len(active.block_table) > 0 and len(forwards) == start + 1,
                    "cancel target was not active with a live KV allocation")
            require("queued" not in scheduler._active_requests and not queued.is_finished()
                    and not queued.block_table and queued.num_computed_tokens == 0
                    and scheduler.waiting_queue.sync_q.qsize() >= 2,
                    "queued cancel target already acquired native work or pages")
            active_pages = list(active.block_table)
            for request in (active, queued):
                engine.add_aborted_req(request)
                engine.add_aborted_req(request, FinishReason.TIMEOUT)
            release.set()
            outcomes = await asyncio.gather(consume(stream, "active", first=first.token_id),
                                            collect(queued), collect(peer))
        actual = dict(zip(("active", "queued", "peer"), outcomes, strict=True))
        require(actual["active"] == {"tokens": references["active"]["tokens"][:1],
                                     "finish_reason": FinishReason.CANCELED.value},
                "active abort did not produce exactly one original token and one canceled terminal")
        require(actual["queued"] == {"tokens": [], "finish_reason": FinishReason.CANCELED.value},
                "queued abort produced tokens or a wrong terminal reason")
        require(actual["peer"] == references["peer"], "cancellation changed the queued peer")
        await drain("after_cancel_wave")
        cancel_trace = scheduled[start:]
        require([entry["request_id"] for entry in cancel_trace] == ["active"] + ["peer"] * NEW_TOKENS,
                "canceled request unexpectedly submitted another native step")
        require(len(forwards) - start == len(cancel_trace), "unexpected native step after cancellation")
        reuse_start = len(forwards)
        reused = {kind: await complete(kind, kind) for kind in LENGTHS}
        require(reused == references, "reusing the canceled and finished request IDs changed outputs")
        reused_steps = scheduled[reuse_start:]
        reused_pages = sorted({page for entry in reused_steps for page in entry["pages"]})
        require(reused_pages and engine.is_healthy()
                and verify_stack(args.site, expected, args.vendor) == stack,
                "reuse failed to allocate KV pages or changed the service identity")
    finally:
        release.set()
        try:
            engine.stop()
        finally:
            native_class.forward = original_forward
            scheduler.schedule = original_schedule
            engine._drain_abort_queue = original_drain
    return {"status": "COMPLETED", "device_pci": CARD_PCI, "model_manifest": manifest,
            "graph_requested": True, "prefix_caching": False, "stack": stack, "references": references,
            "cancel_wave": actual, "reused_ids": reused, "cache_drains": cache_drains,
            "physical_pages": {"at_active_cancel": active_pages, "during_id_reuse": reused_pages,
                               "active_canceled_pages_reallocated": sorted(set(active_pages) & set(reused_pages))},
            "steps": [{"request_id": entry["request_id"], "prefill": entry["prefill"], "execution": report}
                      for entry, report in zip(scheduled, forwards, strict=True)]}


def compare(args):
    baseline, candidate = (json.loads(path.read_text()) for path in (args.baseline, args.candidate))
    common = ("status", "device_pci", "model_manifest", "graph_requested", "prefix_caching",
              "references", "cancel_wave", "reused_ids", "cache_drains", "steps")
    require(baseline["status"] == "COMPLETED" and all(baseline[key] == candidate[key] for key in common),
            "old and candidate outputs, terminal states, allocator state or execution reports differ")
    for library in ("maca", "flash"):
        require(baseline["stack"][library] == candidate["stack"][library], f"{library} mapping differs")
    for library in ("libinfinirt.so", "libinfiniccl.so"):
        require(baseline["stack"]["project"][library] == candidate["stack"]["project"][library],
                f"{library} differs")
    steps = [record["execution"] for record in candidate["steps"]]
    streams = [value for name in ("references", "cancel_wave", "reused_ids") for value in candidate[name].values()]
    return {"status": "METAX_FIXED_SERVICE_ACTIVE_AND_QUEUED_CANCEL_ID_REUSE_MATCH",
            "token_ids_compared": sum(len(stream["tokens"]) for stream in streams),
            "stream_terminals_compared": len(streams),
            "cancel_terminals": candidate["cancel_wave"],
            "reused_ids": list(candidate["reused_ids"]),
            "cache_capacity_after_each_drain": {name: record["usable_blocks"]
                                               for name, record in candidate["cache_drains"].items()},
            "baseline_physical_pages": baseline["physical_pages"],
            "candidate_physical_pages": candidate["physical_pages"],
            "native_execution_modes": dict(Counter(step["mode"] for step in steps)),
            "native_fallback_reasons": dict(Counter(step["fallback_reason"] for step in steps)),
            "device_graph_segments": sum(step["device_graph_segments"] for step in steps),
            "baseline_report_sha256": sha256(args.baseline),
            "candidate_report_sha256": sha256(args.candidate), "performance_measured": False}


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
