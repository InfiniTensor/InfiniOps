#!/usr/bin/env python3
"""Compare installed LM async inference, cancellation, and old-wheel restart."""
import argparse
import asyncio
from contextlib import aclosing
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


OPS_LIBRARY = "infinilm/_lib/libinfiniops.so"
INTERRUPTED_EXIT = 86
STREAM_OPTIONS = {"timeout": 20, "request_timeout": 100}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def load_benchmark(path):
    spec = importlib.util.spec_from_file_location("frozen_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def engine_arguments(model_root):
    return {"model_path": model_root, "device": "cuda", "dtype": "float16",
            "cache_type": "paged", "max_batch_size": 3, "max_tokens": 128,
            "num_blocks": 32, "block_size": 256, "enable_graph": True,
            "attn_backend": "paged-attn", "weight_load_mode": "sync", "enable_prefix_caching": True}


def request_arguments(label, length, sampling_params, *, token_base=100):
    return {"messages": None, "prompt_token_ids": [token_base + i % 79 for i in range(length)],
            "sampling_params": sampling_params, "request_id": label}


def sampling_arguments(limit):
    return {"max_tokens": limit, "top_k": 1, "top_p": 1.0, "temperature": 1.0,
            "seed": 123, "ignore_eos": True}


def verify_nccl_mapping(runtime_identity, nccl_path, digest):
    nccl = Path(nccl_path).resolve()
    mapped = runtime_identity["mapped_elf_files"]
    require({Path(p).resolve() for p in mapped if Path(p).name == nccl.name} == {nccl}
            and mapped[str(nccl)] == digest, "Worker loaded unexpected NCCL bytes or path")


def stage_nccl(runtime, parent, benchmark):
    # The source NCCL can sit beside the legacy Ops. Expose only NCCL to the loader.
    directory = parent / "external-runtime"
    directory.mkdir()
    path = directory / "libnccl.so.2"
    shutil.copyfile(runtime["nccl_library"], path)
    require(benchmark.sha256_file(path) == runtime["nccl_sha256"], "NCCL staging hash differs")
    return path


def check_api(case, benchmark):
    artifact = case["artifact"]
    site = Path(artifact["installed_root"])
    sys.path.insert(0, str(site))
    import infinilm
    from infinilm.llm.llm import AsyncLLMEngine
    from infinilm.llm.request import InferenceRequest
    from infinilm.llm.sampling_params import SamplingParams

    require(Path(infinilm.__file__).resolve() == (site / "infinilm/__init__.py").resolve(),
            "API preflight loaded a different wheel")
    calls = (
        (AsyncLLMEngine, (), engine_arguments("unused")),
        (SamplingParams, (), sampling_arguments(128)),
        (AsyncLLMEngine.add_request, (None,), request_arguments("preflight", 17, None)),
        (AsyncLLMEngine.stream_request, (None, None), STREAM_OPTIONS),
        (AsyncLLMEngine.add_aborted_req, (None, None), {}),
        (InferenceRequest.is_finished, (None,), {}),
    )
    for target, args, kwargs in calls:
        inspect.signature(target).bind(*args, **kwargs)
    native = read(Path(artifact["build_report"]))["wheel"]["native_files"]
    loaded = benchmark.loaded_identity(site, native)
    verify_nccl_mapping(loaded, case["nccl_library"], case["nccl_sha256"])
    return {"status": "FROZEN_ASYNC_API_SIGNATURES_VERIFIED", "site": str(site),
            "libinfiniops": loaded["project"][OPS_LIBRARY], "nccl_library": case["nccl_library"]}


def check_control_plane(case, benchmark):
    """Exercise the installed scheduler and abort queue with synthetic model completions."""
    import threading

    api = check_api(case, benchmark)
    import janus
    from infinilm.llm.llm import AsyncLLMEngine
    from infinilm.llm.request import FinishReason, InferenceRequest
    from infinilm.llm.sampling_params import SamplingParams
    from infinilm.llm.scheduler import Scheduler

    def run(name, *, recurrent):
        scheduler = Scheduler(max_batch_size=3, num_blocks=16, block_size=8,
                              max_num_batched_tokens=128, has_mamba_cache=recurrent,
                              num_mamba_cache_blocks=4, enable_prefix_caching=not recurrent)
        initial = scheduler.get_cache_stats()
        # The actual request control methods use these queue/lock fields. Model
        # execution and the background engine constructor are outside this test.
        engine = AsyncLLMEngine.__new__(AsyncLLMEngine)
        engine._stop_lock = threading.Lock()
        engine._healthy = True
        engine._abort_queue = janus.Queue()
        requests = []

        def submit(request_id, length, start):
            request = InferenceRequest(
                request_id=request_id, prompt_token_ids=list(range(start, start + length)),
                sampling_params=SamplingParams(**sampling_arguments(4)),
            )
            requests.append(request)
            scheduler.add_request(request)
            return request

        def accept(batch, tokens, *, finished=False):
            scheduled = batch.scheduled_requests
            scheduler.accept_model_output(scheduled, [None] * len(scheduled), None)
            for request, token in zip(scheduled, tokens, strict=True):
                request.num_computed_tokens = request.get_total_length()
                scheduler.commit_computed_tokens(request, request.num_computed_tokens)
                request.append_generated_token_id(token)
                if finished:
                    request.mark_finished(FinishReason.LENGTH)
            scheduler.complete_requests(scheduled)

        def cancel(request):
            queue = request.output_queue.sync_q
            engine.add_aborted_req(request)
            engine.add_aborted_req(request, FinishReason.TIMEOUT)
            engine._drain_abort_queue()
            require(request.is_finished() and request.finish_reason == FinishReason.CANCELED,
                    "First queued cancellation did not win")
            require(queue.qsize() == 1, "Cancellation did not emit exactly one terminal notification")
            final = queue.get_nowait()
            require(final.request_id == request.request_id and final.finished and final.token_id == -1
                    and final.finish_reason == FinishReason.CANCELED, "Wrong terminal notification")
            return final.finish_reason.value

        try:
            waiting = submit("waiting", 17, 1)
            waiting_finish = cancel(waiting)
            require(scheduler.schedule() is None and scheduler.get_cache_stats() == initial,
                    "Canceled waiting request acquired cache resources")

            active, peer = submit("active", 17, 32), submit("peer", 25, 64)
            prefill = scheduler.schedule()
            require(prefill is not None and prefill.is_prefill
                    and prefill.scheduled_requests == [active, peer], "Wrong first batch")
            require(active.block_table and peer.block_table
                    and set(active.block_table).isdisjoint(peer.block_table), "Requests share write pages")
            active_pages = len(active.block_table)
            peak = scheduler.get_cache_stats()
            if recurrent:
                require(active.mamba_cache_index is not None and peer.mamba_cache_index is not None
                        and active.mamba_cache_index != peer.mamba_cache_index
                        and peak["num_used_mamba_cache_blocks"] == 2, "Wrong recurrent slot ownership")
            accept(prefill, (301, 302))

            active_finish = cancel(active)
            next_batch = scheduler.schedule()
            require(next_batch is not None and not next_batch.is_prefill
                    and next_batch.scheduled_requests == [peer], "Cancellation removed or replaced the live peer")
            require(tuple(active.generated_token_ids) == (301,), "Canceled request changed its emitted prefix")
            after_cancel = scheduler.get_cache_stats()
            if recurrent:
                require(active.mamba_cache_index is None and after_cancel["num_used_mamba_cache_blocks"] == 1,
                        "Canceled request retained its recurrent slot")
            accept(next_batch, (303,), finished=True)

            reused = submit("active", 17, 32)
            engine.add_aborted_req(active)
            engine._drain_abort_queue()
            require(not reused.is_aborted() and active.output_queue.sync_q.empty(),
                    "Late cancellation reached the reused request ID")
            resumed = scheduler.schedule()
            require(resumed is not None and resumed.is_prefill and resumed.scheduled_requests == [reused],
                    "A retired request ID could not be reused")
            hits = reused.num_local_cached_tokens
            require(hits == (0 if recurrent else 16), "Unexpected prefix-cache reuse after cancellation")
            accept(resumed, (304,), finished=True)
            final = scheduler.get_cache_stats()
            require(scheduler.schedule() is None and final["usable_blocks"] == initial["usable_blocks"]
                    and final["num_free_blocks"] + final["num_used_blocks"] == initial["num_blocks"],
                    f"Usable page capacity did not recover: initial={initial}, final={final}")
            if recurrent:
                require(final["num_free_mamba_cache_blocks"] == initial["num_free_mamba_cache_blocks"]
                        and final["num_used_mamba_cache_blocks"] == initial["num_used_mamba_cache_blocks"],
                        f"Recurrent leases did not return: initial={initial}, final={final}")
            return {"mode": name, "waiting_finish": waiting_finish, "active_finish": active_finish,
                    "canceled_prefix": list(active.generated_token_ids), "peer_tokens": list(peer.generated_token_ids),
                    "reused_request_tokens": list(reused.generated_token_ids), "reused_prefix_tokens": hits,
                    "canceled_request_pages": active_pages, "initial": initial,
                    "after_cancel": after_cancel, "final": final}
        finally:
            for request in requests:
                request.output_queue.close()
            engine._abort_queue.close()
            scheduler.waiting_queue.close()
            scheduler.running_queue.close()

    return {**api, "status": "INSTALLED_ASYNC_CONTROL_PLANE_VERIFIED_WITH_SYNTHETIC_COMPLETIONS",
            "cases": [run("paged_prefix", recurrent=False), run("paged_recurrent", recurrent=True)],
            "device_inference_executed": False}


async def exercise(job, benchmark, failure_report=None):
    wheel = Path(job["manifest"]["root"])
    native = job["manifest"]["native_files"]
    benchmark.verify_wheel_tree(wheel, job["manifest"])
    sys.path.insert(0, str(wheel))
    from infinilm.llm.llm import AsyncLLMEngine
    from infinilm.llm.request import FinishReason
    from infinilm.llm.sampling_params import SamplingParams

    def submit(label, length, limit, *, token_base=100):
        return engine.add_request(**request_arguments(
            label, length, SamplingParams(**sampling_arguments(limit)), token_base=token_base
        ))

    async def consume(req, *, cancel=False, interrupt=False):
        tokens = []
        finish = None
        async with aclosing(engine.stream_request(req, **STREAM_OPTIONS)) as stream:
            async for output in stream:
                require(output.request_id == req.request_id and finish is None,
                        "stream emitted a wrong request or more than one terminal item")
                if output.token_id >= 0:
                    tokens.append(output.token_id)
                    if interrupt:
                        require(not output.finished and not req.is_finished(),
                                "interruption was after request completion")
                        write(Path(job["interruption_report"]), {
                            "status": "INTERRUPTED_AFTER_FIRST_TOKEN",
                            "request_id": req.request_id, "token": tokens[0],
                            "worker_pid": os.getpid(),
                            "runtime": startup_runtime,
                        })
                        require(not req.is_finished(), "request finished before abnormal exit")
                        os._exit(INTERRUPTED_EXIT)
                    if cancel and len(tokens) == 1:
                        engine.add_aborted_req(req)
                if output.finished:
                    finish = output.finish_reason
        require(finish is not None, "stream ended without a terminal item")
        return {"tokens": tokens, "finish": finish.value}

    async def wave(name):
        lengths = (17, 257, 513)
        tasks = [consume(submit(f"{name}-{i}", length, 12)) for i, length in enumerate(lengths)]
        result = await asyncio.wait_for(asyncio.gather(*tasks), timeout=120)
        require(all(len(item["tokens"]) == 12 and item["finish"] == FinishReason.LENGTH.value for item in result),
                f"{name} did not complete every request")
        return result

    engine = AsyncLLMEngine(**engine_arguments(job["model_root"]))
    trace = []
    diagnose_prefix = job.get("diagnose_prefix", False)
    compare_warm_prefix = job.get("compare_warm_prefix", False)
    if diagnose_prefix or compare_warm_prefix:
        scheduler = engine.engine.scheduler
        schedule = scheduler.schedule

        def trace_schedule():
            batch = schedule()
            if batch is not None:
                trace.append({
                    "prefill": batch.is_prefill,
                    "requests": [{"id": req.request_id, "prompt": req.get_prompt_length(),
                                  "cached": req.num_local_cached_tokens,
                                  "computed": req.num_computed_tokens}
                                 for req in batch.scheduled_requests],
                })
            return batch

        # Record the logical prefix depths before decode advances them.
        scheduler.schedule = trace_schedule

    def require_wave_prefix_depths(name, expected):
        hits = {}
        for batch in trace:
            if batch["prefill"]:
                for req in batch["requests"]:
                    hits.setdefault(req["id"], req["cached"])
        actual = tuple(hits.get(f"{name}-{i}") for i in range(len(expected)))
        require(actual == expected, f"{name} prefix depths {actual} differ from {expected}")
    observations = []
    observed = {}
    selected = job["visible"]
    try:
        engine.start()
        startup_runtime = benchmark.loaded_identity(wheel, native)
        benchmark.observe_devices(selected, job["gpu_identity"], os.getpid(), "service_loaded", observations)
        if job.get("interruption_report"):
            await asyncio.wait_for(consume(submit("interrupted", 17, 128), interrupt=True), timeout=120)
            raise RuntimeError("worker did not interrupt the in-flight request")
        initial = await wave("initial")
        observed["completed"] = initial
        loaded = benchmark.loaded_identity(wheel, native)
        observed["runtime"] = loaded
        reference = initial
        if diagnose_prefix or compare_warm_prefix:
            warm = await wave("warm-before-cancel")
            observed["warm_before_cancel"] = warm
        if compare_warm_prefix:
            require_wave_prefix_depths("initial", (0, 0, 0))
            require_wave_prefix_depths("warm-before-cancel", (0, 256, 512))
            # Cold and warm prefill batches have different token counts even for
            # requests shorter than one block. Pair each mode with its own baseline.
            reference = warm
        if diagnose_prefix:
            for label, length in (("short", 17), ("long", 513)):
                for mode in ("cold", "warm"):
                    request = submit(f"isolated-{label}-{mode}", length, 12,
                                     token_base=512 if label == "short" else 640)
                    result = await asyncio.wait_for(consume(request), timeout=120)
                    require(result["finish"] == FinishReason.LENGTH.value and len(result["tokens"]) == 12,
                            "diagnostic request did not complete")
                    observed[request.request_id] = result
            benchmark.observe_devices(selected, job["gpu_identity"], os.getpid(), "service_drained", observations)
            return {**observed, "schedule": trace, "gpu_observations": observations}
        canceled, peer = await asyncio.wait_for(asyncio.gather(
            consume(submit("will-cancel", 257, 128), cancel=True),
            consume(submit("cancel-peer", 513, 12)),
        ), timeout=120)
        observed.update(canceled=canceled, peer=peer)
        require(canceled["finish"] == FinishReason.CANCELED.value and 1 <= len(canceled["tokens"]) < 128,
                "long request did not accept cancellation after its first token")
        require(peer == reference[2], "canceling another request changed the peer")
        resumed = await wave("after-cancel")
        observed["after_cancel"] = resumed
        observed["healthy"] = engine.is_healthy()
        if compare_warm_prefix:
            require_wave_prefix_depths("after-cancel", (0, 256, 512))
            observed["schedule"] = trace
        require(resumed == reference and observed["healthy"], "engine did not recover after cancellation")
        require(canceled["tokens"][:12] == reference[1]["tokens"][:len(canceled["tokens"])],
                "canceled stream prefix differs from the completed request")
        benchmark.observe_devices(selected, job["gpu_identity"], os.getpid(), "service_drained", observations)
        final_runtime = benchmark.loaded_identity(wheel, native)
        require(all(final_runtime[key] == loaded[key] for key in ("project", "system_runtime_identity")),
                "runtime library identity changed")
        return {**observed, "gpu_observations": observations}
    except Exception as error:
        if failure_report is not None:
            try:
                write(failure_report, {"status": "ASYNC_SERVICE_CHECK_FAILED",
                                       "worker_pid": os.getpid(), "error": repr(error),
                                       "gpu_observations": observations, **observed})
            except (OSError, ValueError) as write_error:
                print(f"Failed to write service evidence: {write_error}", file=sys.stderr)
        raise
    finally:
        engine.stop()


def worker(job_path):
    job = read(job_path)
    benchmark = load_benchmark(job["runner"])
    require(Path(sys.executable).resolve() == Path(job["python"]).resolve(), "worker Python differs")
    policy = benchmark.verify_pid_evidence(job["runtime"], job["python"])
    identity = benchmark.parse_process_identity(Path("/proc/self/status").read_text(),
                                                os.readlink("/proc/self/ns/pid"), os.getpid())
    benchmark.verify_worker_namespace(identity, policy)
    result = asyncio.run(exercise(job, benchmark, job_path.parent / "service-failure.json"))
    result.update(status="ASYNC_SERVICE_DRAINED", worker_pid=os.getpid())
    write(job_path.parent / "service-report.json", result)


def archive_phase(config, benchmark, report_path, expected_sha256):
    require(benchmark.sha256_file(report_path) == expected_sha256, "Recovery report bytes changed")
    report = read(report_path)
    require(report["status"] == "BOTH_ARCHIVED_RELEASES_RESTORED_AND_IMPORTED",
            "Recovery report did not verify both releases")
    require(report["environment_lock_sha256"] == config["environment_lock_sha256"],
            "Recovery and inference environments differ")
    for label, role in (("old", "baseline"), ("new", "candidate")):
        require(report["versions"][label]["wheel_sha256"] == config["artifacts"][role]["wheel_sha256"],
                f"Archived {label} wheel differs from the service artifact")

    old = report["versions"]["old"]
    role = config["artifacts"]["baseline"]
    root = Path(old["package"]).parents[1]
    require(root.is_relative_to(report_path.parent / "old" / "venv")
            and root.resolve() != Path(role["installed_root"]).resolve(),
            "Restored wheel must have a separate installation")
    require(benchmark.sha256_file(old["archive"]) == old["archive_sha256"]
            and benchmark.sha256_file(old["wheel"]) == role["wheel_sha256"],
            "Old archive bytes changed")
    build_report = report_path.parent / "old" / "lm-build.json"
    require(benchmark.sha256_file(build_report) == role["build_report_sha256"],
            "Restored build provenance differs")
    build = read(build_report)["wheel"]["native_files"]
    require(old["project_libraries"] == {str(root / name): digest for name, digest in build.items()},
            "Restored project libraries differ from the frozen build")
    sdk_ops = Path(old["restored_sdk"]) / "lib/libinfiniops.so"
    require(benchmark.sha256_file(sdk_ops) == build[OPS_LIBRARY], "Restored SDK Ops changed")
    nccl = report_path.parent / "old" / "external-runtime" / "libnccl.so.2"
    require(old["external_libraries"].get(str(nccl)) == config["runtime"]["nccl_sha256"]
            and benchmark.sha256_file(nccl) == config["runtime"]["nccl_sha256"],
            "Restored NCCL differs from the service dependency")
    artifact = {**role, "wheel": old["wheel"], "installed_root": str(root),
                "build_report": str(build_report)}
    manifest = benchmark.extract_wheel(artifact, root)
    require(manifest["manifest_sha256"] == old["installed_wheel_manifest_sha256"],
            "Restored wheel installation differs from the offline audit")
    return artifact, {"report": str(report_path), "report_sha256": expected_sha256,
                      "sdk_archive_sha256": old["archive_sha256"], "nccl_library": str(nccl)}


def run(config, output, runner, recovery=None, *, diagnose_prefix=False, compare_warm_prefix=False):
    benchmark = load_benchmark(runner)
    lock, inputs = benchmark.verify_inputs(config)
    visible = config["runtime"]["visible_devices"]
    require("," not in visible, "this service matrix needs one visible GPU")
    output.mkdir(exist_ok=False)
    report = {"status": "RUNNING", "verified_inputs": inputs, "phases": []}
    status = output / "report.json"
    results = {}
    gpu_identity = None
    try:
        phases = [("baseline", "baseline"), ("candidate", "candidate"), ("restored", "baseline")]
        if diagnose_prefix:
            require(recovery is None, "prefix diagnostics compare the two original installed wheels")
            phases.pop()
        staged_nccl = stage_nccl(config["runtime"], output, benchmark)
        restored = None
        if recovery:
            restored, report["recovery"] = archive_phase(config, benchmark, *recovery)
            phases.insert(2, ("interrupted", "candidate"))
        for phase, role in phases:
            folder = output / phase
            folder.mkdir()
            artifact = config["artifacts"][role]
            runtime = {**config["runtime"], "nccl_library": str(staged_nccl)}
            if phase == "restored" and restored:
                artifact = restored
                runtime["nccl_library"] = report["recovery"]["nccl_library"]
            require(artifact["installed_root"], f"{role} pip-installed wheel required")
            manifest = benchmark.extract_wheel(artifact, folder)
            observed = []
            gpu_identity = benchmark.idle_devices(visible, gpu_identity, observed)
            write(folder / "admission.json", observed)
            path = folder / "worker.json"
            worker_job = {"manifest": manifest, "model_root": config["model"]["root"], "runner": str(runner),
                          "visible": visible, "gpu_identity": gpu_identity, "runtime": runtime,
                          "python": lock["python"], "diagnose_prefix": diagnose_prefix,
                          "compare_warm_prefix": compare_warm_prefix}
            if phase == "interrupted":
                worker_job["interruption_report"] = str(folder / "service-report.json")
            write(path, worker_job)
            env = {
                "PATH": "/usr/bin:/bin", "HOME": str(folder), "TMPDIR": str(folder), "LANG": "C.UTF-8",
                "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
                "OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": visible,
                "LD_LIBRARY_PATH": str(Path(runtime["nccl_library"]).parent) + ":" + runtime["cuda_root"] + "/lib64",
            }
            argv = [lock["python"], "-I", "-B", str(Path(__file__).resolve()), "--worker", str(path)]
            with (folder / "worker.log").open("x") as log:
                with subprocess.Popen(argv, cwd=folder, env=env, stdin=subprocess.DEVNULL,
                                      stdout=log, stderr=subprocess.STDOUT) as process:
                    try:
                        code = process.wait(timeout=900)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                        raise
            expected_code = INTERRUPTED_EXIT if phase == "interrupted" else 0
            failure = folder / "service-failure.json"
            if code != expected_code and failure.is_file():
                report["failed_worker"] = {
                    "phase": phase, "exit_code": code,
                    "sha256": hashlib.sha256(failure.read_bytes()).hexdigest(),
                }
            require(code == expected_code, f"{phase} exited with {code}; see worker.log")
            evidence = folder / "service-report.json"
            value = read(evidence)
            expected_status = "INTERRUPTED_AFTER_FIRST_TOKEN" if phase == "interrupted" else "ASYNC_SERVICE_DRAINED"
            require(value["status"] == expected_status and value["worker_pid"] == process.pid,
                    f"{phase} worker evidence does not match the completed process")
            verify_nccl_mapping(value["runtime"], runtime["nccl_library"], runtime["nccl_sha256"])
            results[phase] = value
            report["phases"].append({
                "phase": phase, "wheel_sha256": artifact["wheel_sha256"],
                "ops_sha256": manifest["native_files"][OPS_LIBRARY],
                "site": artifact["installed_root"], "exit_code": code,
                "service_report_sha256": hashlib.sha256(evidence.read_bytes()).hexdigest(),
            })
            write(status, report)
        base = results["baseline"]
        if diagnose_prefix:
            candidate = results["candidate"]
            fields = ("completed", "warm_before_cancel", "isolated-short-cold", "isolated-short-warm",
                      "isolated-long-cold", "isolated-long-warm")
            report.update(status="PREFIX_DIAGNOSTICS_RECORDED",
                          schedule_equal=base["schedule"] == candidate["schedule"],
                          output_equal={field: base[field] == candidate[field] for field in fields},
                          cold_warm_equal={role: {
                              "mixed": entry["completed"] == entry["warm_before_cancel"],
                              "short": entry["isolated-short-cold"] == entry["isolated-short-warm"],
                              "long": entry["isolated-long-cold"] == entry["isolated-long-warm"],
                          } for role, entry in results.items()})
            return
        fields = ("completed", "after_cancel", "peer")
        if compare_warm_prefix:
            fields += ("warm_before_cancel",)
        for phase in ("candidate", "restored"):
            other = results[phase]
            require(all(base[field] == other[field] for field in fields),
                    f"{phase} concurrent stream or restart output differs")
            require(base["runtime"]["system_runtime_identity"] == other["runtime"]["system_runtime_identity"],
                    f"{phase} runtime differs")
        if restored:
            interrupted = results["interrupted"]
            require(interrupted["request_id"] == "interrupted"
                    and interrupted["token"] == base["completed"][0]["tokens"][0],
                    "Interrupted request did not reproduce the old baseline's first token")
            report["status"] = "ASYNC_SERVICE_AND_ARCHIVED_ROLLBACK_AGREE_AFTER_PROCESS_EXIT"
        else:
            report["status"] = "ASYNC_SERVICE_AND_OLD_WHEEL_RESTART_AGREE"
    except Exception as error:
        report.update(status="FAILED", error=repr(error))
        raise
    finally:
        write(status, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--runner", type=Path)
    parser.add_argument("--recovery-report", type=Path)
    parser.add_argument("--recovery-report-sha256")
    parser.add_argument("--preflight-recovery", action="store_true")
    parser.add_argument("--check-api", type=Path)
    parser.add_argument("--check-control-plane", type=Path)
    prefix = parser.add_mutually_exclusive_group()
    prefix.add_argument("--diagnose-prefix", action="store_true",
                        help="collect paired cache-hit and schedule traces without qualifying release")
    prefix.add_argument("--compare-warm-prefix", action="store_true",
                        help="verify cold and warm waves separately against the old wheel")
    args = parser.parse_args()
    if args.worker:
        worker(args.worker.resolve())
    elif args.check_api or args.check_control_plane:
        require(args.runner, "runner is required for API preflight")
        path = args.check_api or args.check_control_plane
        check = check_control_plane if args.check_control_plane else check_api
        require(not (args.check_api and args.check_control_plane), "Select one host check")
        print(json.dumps(check(read(path.resolve()), load_benchmark(args.runner.resolve()))))
    else:
        require(args.config and args.runner, "config and runner are required")
        require(bool(args.recovery_report) == bool(args.recovery_report_sha256),
                "recovery report path and SHA-256 are required together")
        recovery = (args.recovery_report.resolve(), args.recovery_report_sha256) if args.recovery_report else None
        config, runner = read(args.config), args.runner.resolve()
        if args.preflight_recovery:
            require(recovery, "recovery report is required for preflight")
            artifact, evidence = archive_phase(config, load_benchmark(runner), *recovery)
            print(json.dumps({"status": "ARCHIVED_ROLLBACK_INPUTS_VERIFIED",
                              "artifact": artifact, "recovery": evidence}))
        else:
            require(args.output, "output is required")
            run(config, args.output.resolve(), runner, recovery, diagnose_prefix=args.diagnose_prefix,
                compare_warm_prefix=args.compare_warm_prefix)


if __name__ == "__main__":
    main()
