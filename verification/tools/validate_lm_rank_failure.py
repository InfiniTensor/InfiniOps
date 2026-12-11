#!/usr/bin/env python3
"""Exercise the fixed pipeline control plane and recovery from an exiting rank."""

import argparse
import importlib
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_lm_async_service import load_benchmark, read, require, verify_nccl_mapping, write


RANK_EXIT = 77
COLLECTIVE_FAIL_STOP = 86
LOOPBACK = "127.0.0.1"
CONTROL_TOKENS = [11, 17, 19]


def pinned_wheel(job):
    benchmark = load_benchmark(job["runner"])
    manifest = job["manifest"]
    wheel = Path(manifest["root"])
    benchmark.verify_wheel_tree(wheel, manifest)
    sys.path.insert(0, str(wheel))
    importlib.import_module("infinilm")

    identity = benchmark.loaded_identity(wheel, manifest["native_files"])
    runtime = job["runtime"]
    verify_nccl_mapping(identity, runtime["nccl_library"], runtime["nccl_sha256"])
    return identity["project"]["infinilm/_lib/libinfiniops.so"]


def observe_rank_device(job, visible, report):
    benchmark = load_benchmark(job["runner"])
    evidence = benchmark.verify_pid_evidence(job["runtime"], job["python"])
    process = benchmark.parse_process_identity(Path("/proc/self/status").read_text(),
                                               os.readlink("/proc/self/ns/pid"), os.getpid())
    benchmark.verify_worker_namespace(process, evidence)
    observations = []
    benchmark.observe_devices(visible, {visible: job["gpu_identity"][visible]}, os.getpid(),
                              "rank_model_initialized", observations)
    write(report, observations)


def rank_worker(job, folder, port):
    ops = pinned_wheel(job)
    from infinilm.distributed.pipeline_transport import PipelineWorkerClient

    runner = None
    if job["backend"] == "cuda":
        from infinilm.config.engine_config import EngineConfig
        from infinilm.llm.model_runner.model_runner import ModelRunner

        config = EngineConfig(**pipeline_options(job, port), pipeline_parallel_stage=1)
        runner = ModelRunner(config, initialize_processor=False)
        observe_rank_device(job, job["rank_gpu"], folder / "stage-1-admission.json")

    def observe_forward(**payload):
        if runner is None:
            require(payload == {"tokens": CONTROL_TOKENS}, "Control payload was not received intact")
        if job["exit_on_forward"]:
            write(folder / "rank-event.json", {"stage": 1, "pid": os.getpid(), "event": "forward_received",
                                               "ops": ops})
            os._exit(RANK_EXIT)
        if runner is not None:
            return runner.model_engine.forward(**payload)
        return None

    proxy = SimpleNamespace(model_engine=SimpleNamespace(forward=observe_forward))
    try:
        client = PipelineWorkerClient(proxy, LOOPBACK, port, pp_stage=1)
        write(folder / "rank-ready.json", {"stage": 1, "pid": os.getpid(), "ops": ops})
        client.serve_forever()
    finally:
        if runner is not None:
            runner.close()


def pipeline_options(job, port):
    return {
        "model_path": job["model_root"], "device": "cuda", "dtype": "float16",
        "tensor_parallel_size": 1, "pipeline_parallel_size": 2, "master_addr": LOOPBACK, "master_port": port,
        "cache_type": "paged", "max_batch_size": 1, "max_tokens": 4, "num_blocks": 8, "block_size": 256,
        "enable_graph": False, "attn_backend": "paged-attn", "weight_load_mode": "sync",
    }


def coordinator_cpu(job, port):
    from infinilm.distributed.pipeline_transport import PipelineControlServer

    server = PipelineControlServer(2, port, bind_addr=LOOPBACK, startup_timeout_s=30, forward_timeout_s=10)
    try:
        server.dispatch_forward({"tokens": CONTROL_TOKENS})
        try:
            server.wait_forward()
        except ConnectionError as error:
            require(job["exit_on_forward"] and str(error) == "pipeline control connection closed",
                    f"Unexpected pipeline error: {error}")
            try:
                server.dispatch_forward({"tokens": CONTROL_TOKENS})
            except RuntimeError as retry:
                require(str(retry) == "pipeline control plane is closed", "Aborted control plane accepted a retry")
            else:
                raise RuntimeError("Request was resent to a failed rank")
            return {"error": type(error).__name__, "message": str(error), "later_request_rejected": True}
        require(not job["exit_on_forward"], "Rank fault did not surface")
        return {"acknowledged_tokens": CONTROL_TOKENS}
    finally:
        server.close()


def coordinator_cuda(job, port, folder):
    from infinilm.distributed.pipeline_transport import PipelineControlServer
    from infinilm.llm.llm import LLM
    from infinilm.llm.model_runner import model_runner
    from infinilm.llm.request import FinishReason, InferenceRequest
    from infinilm.llm.sampling_params import SamplingParams

    # Keep the unchanged control protocol on loopback inside this test process.
    model_runner.PipelineControlServer = lambda size, endpoint: PipelineControlServer(size, endpoint, bind_addr=LOOPBACK)
    llm = LLM(**pipeline_options(job, port))
    try:
        observe_rank_device(job, job["coordinator_gpu"], folder / "stage-0-admission.json")
        engine = llm.engine
        request = InferenceRequest(
            request_id="rank-exit-during-forward", prompt_token_ids=[100 + i % 79 for i in range(17)],
            sampling_params=SamplingParams(max_tokens=4, top_k=1, top_p=1.0, temperature=0.0,
                                          seed=19, ignore_eos=True),
            eos_token_ids=engine.eos_token_ids,
        )
        engine.add_request(request)
        write(folder / "coordinator-request.json", {
            "pid": os.getpid(), "request_id": request.request_id,
            "initial_output_tokens": list(request.generated_token_ids),
        })
        try:
            for _ in range(20):
                if request.is_finished():
                    break
                engine.step()
        except (ConnectionError, RuntimeError, OSError, TimeoutError) as error:
            require(job["exit_on_forward"] and not request.generated_token_ids,
                    f"Unexpected failure or output after rank exit: {error}")
            return {"error": type(error).__name__, "message": str(error), "partial_tokens": []}
        require(not job["exit_on_forward"] and request.finish_reason == FinishReason.LENGTH
                and len(request.generated_token_ids) == 4, "The healthy pipeline did not complete")
        return {"tokens": list(request.generated_token_ids), "finish": str(request.finish_reason)}
    finally:
        llm.close()


def cuda_coordinator_worker(job_file, port):
    job = read(job_file)
    folder = job_file.parent
    ops = pinned_wheel(job)
    write(folder / "coordinator-startup.json", {"pid": os.getpid(), "ops": ops})
    result = coordinator_cuda(job, port, folder)
    write(folder / "coordinator-result.json", result)


def collect_cuda_coordinator(folder, exit_code, pid, ops, expect_rank_exit):
    require(read(folder / "coordinator-startup.json") == {"pid": pid, "ops": ops},
            "Coordinator did not start with the selected wheel")
    require(read(folder / "coordinator-request.json") == {
        "pid": pid, "request_id": "rank-exit-during-forward", "initial_output_tokens": [],
    }, "Coordinator did not enter the live forward with an empty output")
    result = folder / "coordinator-result.json"
    if exit_code == 0:
        return read(result)
    require(expect_rank_exit and exit_code == COLLECTIVE_FAIL_STOP and not result.exists()
            and "[InfiniCCL ERROR]" in (log := (folder / "coordinator.log").read_text(errors="replace"))
            and "remote process exited or there was a network error" in log,
            f"Unexpected CUDA coordinator exit: {exit_code}")
    # The pinned collective enforces fail-stop on an in-flight transport failure.
    # Only the successful coordinator-result path publishes a request result.
    return {"error": "ProcessExit", "exit_code": exit_code,
            "message": "InfiniCCL remote process exited", "partial_tokens": []}


def session(job_file):
    job = read(job_file)
    folder = job_file.parent
    with socket.socket() as sock:
        sock.bind((LOOPBACK, 0))
        port = sock.getsockname()[1]
    ops = pinned_wheel(job)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=job["rank_gpu"] if job["backend"] == "cuda" else "")
    with (folder / "rank.log").open("xb") as log, subprocess.Popen(
        [job["python"], "-I", "-B", str(Path(__file__).resolve()), "--rank", str(job_file), str(port)],
        cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
    ) as child:
        try:
            coordinator_pid = os.getpid()
            if job["backend"] == "cuda":
                with (folder / "coordinator.log").open("xb") as log, subprocess.Popen(
                    [job["python"], "-I", "-B", str(Path(__file__).resolve()),
                     "--coordinator", str(job_file), str(port)],
                    cwd=folder, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                ) as coordinator:
                    try:
                        code = coordinator.wait(timeout=180)
                    except subprocess.TimeoutExpired:
                        coordinator.kill()
                        coordinator.wait()
                        raise
                coordinator_pid = coordinator.pid
                observation = collect_cuda_coordinator(folder, code, coordinator.pid, ops, job["exit_on_forward"])
            else:
                observation = coordinator_cpu(job, port)
            exit_code = child.wait(timeout=30)
            ready = read(folder / "rank-ready.json")
            require(ready["ops"] == ops and ready["pid"] == child.pid, "Rank did not use the selected wheel")
            expected = RANK_EXIT if job["exit_on_forward"] else 0
            require(exit_code == expected, f"Rank exited with {exit_code}, expected {expected}")
            event = None
            if job["exit_on_forward"]:
                event = read(folder / "rank-event.json")
                require(event["stage"] == 1 and event["pid"] == child.pid
                        and event["event"] == "forward_received" and event["ops"] == ops,
                        "Injected rank exited before receiving a live forward")
            write(folder / "report.json", {
                "status": "RANK_DISCONNECT_AND_REQUEST_RESULT_RECORDED", "backend": job["backend"],
                "result": observation, "rank_event": event, "rank_exit": exit_code, "ops": ops,
                "session_pid": os.getpid(), "coordinator_pid": coordinator_pid, "rank_pid": child.pid,
            })
        finally:
            if child.poll() is None:
                child.send_signal(signal.SIGTERM)
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_mutually_exclusive_group(required=True)
    sub.add_argument("--session", type=Path)
    sub.add_argument("--rank", nargs=2, metavar=("CONFIG", "PORT"))
    sub.add_argument("--coordinator", nargs=2, metavar=("CONFIG", "PORT"))
    args = parser.parse_args()
    if args.session:
        session(args.session.resolve())
    elif args.coordinator:
        path, port = args.coordinator
        cuda_coordinator_worker(Path(path).resolve(), int(port))
    else:
        path, port = args.rank
        rank_worker(read(Path(path)), Path(path).parent, int(port))


if __name__ == "__main__":
    main()
