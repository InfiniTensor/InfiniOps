#!/usr/bin/env python3
"""Measure the original installed InfiniLM HTTP/SSE server over loopback."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_lm_async_service import load_benchmark, read, require, verify_nccl_mapping, write


LOOPBACK = "127.0.0.1"
READY = re.compile(r"Uvicorn running on http://127\.0\.0\.1:(\d+)")
ROUTE = "/v1/chat/completions"


def is_metax(job):
    platform = job.get("platform", "cuda")
    require(platform in ("cuda", "metax"), f"Unknown HTTP platform: {platform}")
    return platform == "metax"


def application(job, directory):
    benchmark = load_benchmark(Path(job["runner"]))
    lock_path = Path(job["overlay"]["lock"])
    require(benchmark.sha256_file(lock_path) == job["overlay"]["sha256"], "HTTP runtime lock changed")
    overlay = read(lock_path)
    metax = is_metax(job)
    if metax:
        import metax_http_evidence as maca
        from validate_lm_moe_ep import model_identity

        runtime = maca.environment(job, benchmark)
        require(overlay["status"] == "LOCKED_METAX_CP310_HTTP_OVERLAY_READY"
                and overlay["input_lock_sha256"] == runtime["overlay_inputs_sha256"], "Unexpected MetaX overlay")
        target = lock_path.parent / "site"
        sys.path[:0] = runtime["python_paths"]
        maca.verify_device(job, runtime, benchmark)
        model_lock = maca.checked_path(benchmark, job["model_lock"], job["model_lock_sha256"])
        require(model_identity(Path(job["model_root"]), model_lock, benchmark) == job["model_manifest_sha256"],
                "Wrong MetaX model manifest")
    else:
        require(overlay["status"] == "HTTP_RUNTIME_OVERLAY_VERIFIED"
                and overlay["frozen_base_sha256"] == job["environment_lock_sha256"], "Unexpected CUDA overlay")
        target = Path(overlay["site"])
    require(benchmark.tree_manifest(target) == overlay["files"], "HTTP runtime bytes changed")
    manifest = job["manifest"]
    wheel = Path(manifest["root"])
    benchmark.verify_wheel_tree(wheel, manifest)
    sys.path[:0] = [str(wheel), str(target)]
    import fastapi
    import uvicorn
    from infinilm.server.inference_server import InferenceServer

    require(all(Path(module.__file__).is_relative_to(target) for module in (fastapi, uvicorn)),
            "Server dependency loaded outside the locked overlay")
    identity = benchmark.parse_process_identity(Path("/proc/self/status").read_text(),
                                                os.readlink("/proc/self/ns/pid"), os.getpid())
    if metax:
        require(identity["namespace_pids"] == [os.getpid()], "Unverified MetaX PID translation")
        loaded = maca.loaded_identity(wheel, manifest, runtime, benchmark)
        service = maca.service_arguments(job)
    else:
        runtime = job["runtime"]
        loaded = benchmark.loaded_identity(wheel, manifest["native_files"])
        verify_nccl_mapping(loaded, runtime["nccl_library"], runtime["nccl_sha256"])
        if not job["preflight"]:
            verified = benchmark.verify_pid_evidence(runtime, job["python"])
            benchmark.verify_worker_namespace(identity, verified)
        service = {
            "device": "cuda", "dtype": "float16", "cache_type": "paged", "max_batch_size": 3,
            "max_tokens": 128, "num_blocks": 48, "block_size": 256, "enable_graph": True,
            "attn_backend": "paged-attn", "weight_load_mode": "sync", "ignore_eos": True,
            "enable_prefix_caching": True,
        }
    stat = Path("/proc/self/stat").read_text().split(") ", 1)[1].split()
    write(directory / "server-identity.json", {
        "pid": os.getpid(), "start_ticks": int(stat[19]),
        "linux_boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "native": loaded, "overlay_sha256": job["overlay"]["sha256"],
    })
    server = InferenceServer(model_path=job["model_root"], host=LOOPBACK, port=0, **service)
    if metax:
        maca.capture_initial_mode(server, directory)
    try:
        if job["preflight"]:
            # Use the original route factory without invoking its GPU lifespan.
            uvicorn.run(server._create_app(), host=LOOPBACK, port=0, lifespan="off")
        else:
            server.start()
    except KeyboardInterrupt:
        # Uvicorn may re-raise the handled SIGINT after its graceful shutdown.
        pass
    if metax:
        require(maca.loaded_identity(wheel, manifest, runtime, benchmark) == loaded,
                "MetaX runtime mapping changed during service")


def call_json(port, method, route, data=None):
    connection = http.client.HTTPConnection(LOOPBACK, port, timeout=180)
    try:
        connection.request(method, route, body=data, headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()


def routes(port, model):
    checks = {}
    for name, method, path, body, status in (
        ("health", "GET", "/health", None, 200),
        ("v1_models", "GET", "/v1/models", None, 200),
        ("legacy_models", "GET", "/models", None, 200),
        ("bad_json", "POST", ROUTE, b"{", 400),
        ("no_message", "POST", "/chat/completions", b"{}", 400),
    ):
        code, payload = call_json(port, method, path, body)
        require(code == status, f"Unexpected HTTP status: {name}")
        if name.endswith("_models"):
            require([value["id"] for value in payload["data"]] == [model], "Unexpected model identity")
            payload = {"models": [model]}
        checks[name] = {"status": code, "body": payload}
    require(checks["health"]["body"] == {"status": "healthy"}, "Unexpected health response")
    return checks


def payload_for(model, case, *, stream):
    return json.dumps({
        "model": model, "messages": [{"role": "user", "content": case["prompt"]}],
        "stream": stream, "temperature": 0, "top_k": 1, "top_p": 1, "max_tokens": case["decode"],
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()


def stream_request(port, label, payload):
    connection = http.client.HTTPConnection(LOOPBACK, port, timeout=180)
    begin = time.perf_counter_ns()
    first = finish = identifier = None
    content = []
    try:
        connection.request("POST", ROUTE, body=payload, headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        require(response.status == 200 and response.getheader("Content-Type", "").startswith("text/event-stream"),
                "Response is not a successful SSE stream")
        for raw in iter(response.readline, b""):
            at = time.perf_counter_ns()
            if not raw.strip():
                continue
            require(raw.startswith(b"data: "), "Unsupported SSE frame")
            data = raw.removeprefix(b"data: ").strip()
            if data == b"[DONE]":
                require(first and finish == "length" and at >= first, "Incomplete or errored completion")
                return {"case": label, "first_content_ns": first - begin, "request_ns": at - begin,
                        "sha256": hashlib.sha256("".join(content).encode()).hexdigest(),
                        "finish": finish}
            chunk = json.loads(data)
            if identifier is None:
                identifier = chunk["id"]
            require(chunk["id"] == identifier and finish is None, "SSE request identity or ordering changed")
            choice, = chunk["choices"]
            text = choice["delta"].get("content")
            if text:
                if first is None:
                    first = at
                content.append(text)
            if choice["finish_reason"] is not None:
                finish = choice["finish_reason"]
        raise RuntimeError("Missing SSE terminal marker")
    finally:
        connection.close()


def run_requests(port, model, workload):
    cases = workload["cases"]
    expected = [(case["id"], payload_for(model, case, stream=True)) for case in cases]
    code, public = call_json(port, "POST", ROUTE, payload_for(model, cases[0], stream=False))
    require(code == 200 and public["choices"][0]["finish_reason"] == "length"
            and public["usage"]["completion_tokens"] == cases[0]["decode"], "Nonstreaming completion differs")
    samples = []
    with ThreadPoolExecutor(max_workers=len(expected)) as pool:
        def wave():
            pending = [pool.submit(stream_request, port, label, body) for label, body in expected]
            return [future.result() for future in pending]
        for _ in range(workload["warmup_waves"]):
            wave()
        started = time.perf_counter_ns()
        for _ in range(workload["measured_waves"]):
            samples.extend(wave())
        elapsed = time.perf_counter_ns() - started
    require(elapsed > 0, "No elapsed measurement")
    return {"samples": samples, "elapsed_ns": elapsed,
            "nonstreaming": public["usage"], "nonstreaming_sha256": hashlib.sha256(
                public["choices"][0]["message"]["content"].encode()).hexdigest()}


def wait_for_socket(process, log):
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        require(process.poll() is None, "HTTP process exited before readiness")
        match = READY.search(log.read_text(errors="replace"))
        if match:
            return int(match[1])
        time.sleep(0.1)
    raise TimeoutError("No loopback listener opened")


def worker_environment(job, directory, metax_runtime=None):
    env = {
        "PATH": "/usr/bin:/bin", "HOME": str(directory), "TMPDIR": str(directory), "LANG": "C.UTF-8",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "1",
    }
    if metax_runtime is None:
        runtime = job["runtime"]
        env["CUDA_VISIBLE_DEVICES"] = "" if job["preflight"] else runtime["visible_devices"]
        env["LD_LIBRARY_PATH"] = str(Path(runtime["nccl_library"]).parent) + ":" + runtime["cuda_root"] + "/lib64"
    else:
        wheel_libs = str(Path(job["manifest"]["root"]) / "infinilm/_lib")
        env["LD_LIBRARY_PATH"] = ":".join([wheel_libs, *metax_runtime["library_paths"]])
    return env


def worker(job_path, job, directory):
    benchmark = load_benchmark(Path(job["runner"]))
    metax = is_metax(job)
    runtime = job["runtime"]
    log = directory / "uvicorn.log"
    argv = [job["python"], "-I", "-B", str(Path(__file__).resolve()), "--server", str(job_path)]
    platform_runtime = None
    if metax:
        import metax_http_evidence as maca

        require(not job["preflight"], "Use the separate MetaX host routes preflight without a GPU")
        maca.service_arguments(job)
        maca.validate_reservation(job, benchmark)
        maca.verify_wheel_archive(job, benchmark)
        platform_runtime = maca.environment(job, benchmark)
        idle = [maca.observe_device(job, platform_runtime, benchmark, None, "admission-first")]
        time.sleep(2)
        idle.append(maca.observe_device(job, platform_runtime, benchmark, None, "admission-second"))
    env = worker_environment(job, directory, platform_runtime)
    with log.open("x") as out, subprocess.Popen(
        argv, cwd=directory, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
    ) as process:
        try:
            port = wait_for_socket(process, log)
            model = Path(job["model_root"]).name
            checked = routes(port, model)
            identity = read(directory / "server-identity.json")
            require(identity["pid"] == process.pid, "HTTP server PID differs")
            observations = []
            if job["preflight"]:
                result = {"status": "LOOPBACK_ROUTES_PREFLIGHT_PASSED"}
            elif metax:
                listeners = maca.verify_loopback(process.pid, port)
                status, _ = call_json(port, "POST", ROUTE, payload_for(model, job["workload"]["cases"][0], stream=False))
                require(status == 200, "Native execution witness request failed")
                execution = read(directory / "initial-execution.json")
                require(execution == {"native_reports": [maca.EAGER_REPORT] * 2, "method_restored": True},
                        "Invalid MetaX native execution witness")
                observations.append(maca.observe_device(job, platform_runtime, benchmark, process.pid,
                                                        "before_http_requests"))
                measured = run_requests(port, model, job["workload"])
                require(measured["nonstreaming"]["prompt_tokens"] == job["prompt_tokens"],
                        "MetaX rendered prompt token count changed")
                observations.append(maca.observe_device(job, platform_runtime, benchmark, process.pid,
                                                        "after_http_requests"))
                result = {
                    "status": "HTTP_REQUESTS_RECORDED" if job["measurement_kind"] == "formal"
                    else "HTTP_WORKER_SMOKE_RECORDED",
                    **measured, "measurement_kind": job["measurement_kind"], "device_observations": observations,
                    "listeners": listeners, "execution_witness": execution,
                }
            else:
                for stage in ("before_http_requests", "after_http_requests"):
                    if stage == "after_http_requests":
                        measured = run_requests(port, model, job["workload"])
                    benchmark.observe_devices(runtime["visible_devices"], job["gpu_identity"],
                                              process.pid, stage, observations)
                result = {"status": "HTTP_REQUESTS_RECORDED", **measured, "device_observations": observations}
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
            try:
                code = process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise
    require(code == 0, "HTTP child did not shut down cleanly")
    if metax:
        idle.append(maca.observe_device(job, platform_runtime, benchmark, None, "released"))
        maca.validate_reservation(job, benchmark)
        result["idle_observations"] = idle
    report = {**result, "routes": checked, "identity": identity, "case_sha256": benchmark.sha256_file(job_path)}
    write(directory / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--job", type=Path)
    group.add_argument("--server", type=Path)
    args = parser.parse_args()
    job_path = (args.server or args.job).resolve()
    job = read(job_path)
    if args.server:
        application(job, job_path.parent)
    else:
        worker(job_path, job, job_path.parent)


if __name__ == "__main__":
    main()
