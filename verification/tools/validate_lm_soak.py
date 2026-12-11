#!/usr/bin/env python3
"""Exercise long-lived, unmodified InfiniLM workers and preserve stability evidence."""

import argparse
import asyncio
from contextlib import aclosing
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_lm_async_service import (
    STREAM_OPTIONS, engine_arguments, load_benchmark, read, request_arguments, require,
    sampling_arguments, verify_nccl_mapping, write,
)


def verify_profile(profile, benchmark):
    model = Path(profile["model_root"])
    lock = Path(profile["model_lock"])
    require(benchmark.sha256_file(lock) == profile["model_lock_sha256"], "Model lock changed")
    expected = read(lock)
    actual = benchmark.tree_manifest(model)
    if lock.is_relative_to(model):
        actual.pop(lock.relative_to(model).as_posix())
    require(actual == expected["files"]
            and benchmark.manifest_digest(actual) == expected["manifest_sha256"], "Model bytes changed")
    opts = profile["options"]
    waves = profile["waves"]
    require(model.is_absolute() and type(opts["tensor_parallel_size"]) is int
            and opts["tensor_parallel_size"] > 0 and waves and all(wave for wave in waves),
            "Missing model, ranks or workload")
    require("model_path" not in opts and opts.get("device", "cuda") == "cuda",
            "The frozen model and CUDA device cannot be overridden")
    config = read(model / "config.json")
    require(config["vocab_size"] >= 179, "Vocabulary is too small for the frozen token stream")
    bound = config["max_position_embeddings"]
    for wave in waves:
        require(len(wave) <= opts.get("max_batch_size", 3), "Wave exceeds batch capacity")
        occupied = 0
        for prompt_tokens, new_tokens in wave:
            require(type(prompt_tokens) is int and type(new_tokens) is int
                    and 0 < prompt_tokens and 0 < new_tokens and prompt_tokens + new_tokens <= bound,
                    "Requested lengths exceed model domain")
            if opts.get("cache_type", "paged") == "static":
                require(prompt_tokens + new_tokens <= opts.get("max_cache_len", 4096),
                        "Requested lengths exceed static KV capacity")
            else:
                block = opts.get("block_size", 256)
                occupied += (prompt_tokens + new_tokens + block - 1) // block
        require(occupied <= opts.get("num_blocks", 32), "Concurrent requests exceed paged KV capacity")
    return expected["manifest_sha256"]


def memory_sample(observation):
    rows = csv.reader(observation["commands"][0]["stdout"].splitlines())
    gpu = {row[0].strip(): int(row[3]) for row in rows}
    status = Path("/proc/self/status").read_text()
    rss = int(next(line.split()[1] for line in status.splitlines() if line.startswith("VmRSS:")))
    return {"gpu_mib": gpu, "rss_kib": rss}


async def wave_tokens(engine, requests, labels, SamplingParams, finish_reason):
    async def one(request, label):
        length, limit = request
        params = SamplingParams(**sampling_arguments(limit))
        submitted = engine.add_request(**request_arguments(label, length, params))
        tokens = []
        finished = False
        async with aclosing(engine.stream_request(submitted, **STREAM_OPTIONS)) as stream:
            async for output in stream:
                require(output.request_id == label and not finished, "Stream crossed requests or emitted after finish")
                if output.token_id >= 0:
                    tokens.append(output.token_id)
                if output.finished:
                    require(output.finish_reason == finish_reason, f"{label} ended for {output.finish_reason}")
                    finished = True
        require(finished and len(tokens) == limit, f"{label} did not return all {limit} tokens")
        return tokens

    return await asyncio.wait_for(asyncio.gather(*(one(req, label) for req, label in zip(requests, labels))),
                                  timeout=240)


async def sustain(engine, waves, seconds, expected, next_wave, sample, *, interval=30, clock=time.monotonic):
    """Run every wave before starting the duration clock, then continuously replay the set."""
    require(type(seconds) is int and seconds > 0, "duration must be positive seconds")
    oracle = []
    for index, wave in enumerate(waves):
        tokens = await next_wave(engine, wave, f"warm-{index}")
        if expected is not None:
            require(tokens == expected[index], f"Wave {index} differs from the baseline")
        oracle.append(tokens)
    sample("warm", 0, 0, 0)
    started = clock()
    last = started
    cycles = requests = tokens = 0
    while True:
        for index, wave in enumerate(waves):
            actual = await next_wave(engine, wave, f"cycle-{cycles}-{index}")
            require(actual == oracle[index] and engine.is_healthy(), f"Wave {index} output or engine health changed")
            requests += len(wave)
            tokens += sum(len(seq) for seq in actual)
        cycles += 1
        now = clock()
        end = now - started >= seconds
        if end or now - last >= interval:
            sample("complete" if end else "running", now - started, requests, tokens)
            last = now
        if end:
            return {"elapsed_s": now - started, "cycles": cycles, "requests": requests,
                    "output_tokens": tokens, "oracle": oracle}


async def monitor(job, benchmark, output, manifest_sha256):
    manifest = job["manifest"]
    wheel = Path(manifest["root"])
    benchmark.verify_wheel_tree(wheel, manifest)
    sys.path.insert(0, str(wheel))
    from infinilm.llm.llm import AsyncLLMEngine
    from infinilm.llm.request import FinishReason
    from infinilm.llm.sampling_params import SamplingParams

    profile, runtime = job["profile"], job["runtime"]
    rank_count = len(runtime["visible_devices"].split(","))
    require(rank_count == profile["options"]["tensor_parallel_size"], "Profile ranks differ from admitted GPUs")
    arguments = {**engine_arguments(profile["model_root"]), **profile["options"]}
    engine = AsyncLLMEngine(**arguments)
    started = time.monotonic()
    with (output / "samples.jsonl").open("x", encoding="utf-8") as raw:
        def sample(phase, elapsed, request_count, output_tokens):
            observations = []
            benchmark.observe_devices(runtime["visible_devices"], job["gpu_identity"], os.getpid(),
                                      phase, observations)
            record = {"phase": phase, "active_s": elapsed, "requests": request_count,
                      "tokens": output_tokens, "wall_ns": time.time_ns(),
                      "observation": observations[-1], **memory_sample(observations[-1])}
            raw.write(json.dumps(record, allow_nan=False) + "\n")
            raw.flush()

        async def dispatch(engine, wave, prefix):
            ids = [f"{prefix}-{index}" for index in range(len(wave))]
            return await wave_tokens(engine, wave, ids, SamplingParams, FinishReason.LENGTH)

        try:
            engine.start()
            loaded = benchmark.loaded_identity(wheel, manifest["native_files"])
            verify_nccl_mapping(loaded, runtime["nccl_library"], runtime["nccl_sha256"])
            load_time = time.monotonic() - started
            sample("loaded", 0, 0, 0)
            result = await sustain(engine, profile["waves"], job["seconds"], job["baseline_oracle"], dispatch, sample)
            end = benchmark.loaded_identity(wheel, manifest["native_files"])
            require(all(loaded[key] == end[key] for key in ("project", "system_runtime_identity")),
                    "Runtime library identity changed")
        finally:
            engine.stop()
    return {**result, "model_manifest_sha256": manifest_sha256, "library_identity": end,
            "load_and_audit_s": load_time, "samples_sha256": benchmark.sha256_file(output / "samples.jsonl")}


def worker(job_file):
    job = read(job_file)
    benchmark = load_benchmark(job["runner"])
    output = job_file.parent
    evidence = output / "report.json"
    report = {"status": "RUNNING", "pid": os.getpid(), "profile": job["profile"]["id"],
              "input_sha256": benchmark.sha256_file(job_file)}
    write(evidence, report)
    try:
        require(Path(sys.executable).resolve() == Path(job["python"]).resolve(), "Unexpected Python")
        pid_policy = benchmark.verify_pid_evidence(job["runtime"], job["python"])
        observed = benchmark.parse_process_identity(Path("/proc/self/status").read_text(),
                                                    os.readlink("/proc/self/ns/pid"), os.getpid())
        benchmark.verify_worker_namespace(observed, pid_policy)
        manifest_sha256 = verify_profile(job["profile"], benchmark)
        if job["baseline_oracle"] is not None:
            require(len(job["profile"]["waves"]) == len(job["baseline_oracle"]), "Baseline wave set differs")
        report.update(asyncio.run(monitor(job, benchmark, output, manifest_sha256)))
        report["status"] = "SOAK_WORKER_COMPLETED"
    except Exception as error:
        report.update(status="FAILED", error=repr(error))
        raise
    finally:
        write(evidence, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--check-profile", type=Path)
    parser.add_argument("--runner", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker.resolve())
    else:
        require(args.check_profile and args.runner, "Profile and benchmark runner are required")
        benchmark = load_benchmark(args.runner.resolve())
        profile = read(args.check_profile)
        print(json.dumps({"status": "SOAK_PROFILE_VERIFIED", "profile": profile["id"],
                          "model_manifest_sha256": verify_profile(profile, benchmark)}))


if __name__ == "__main__":
    main()
