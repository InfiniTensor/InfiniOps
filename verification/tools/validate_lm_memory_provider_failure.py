#!/usr/bin/env python3
"""Exercise bounded allocator and vendor-call failures through a fixed InfiniLM wheel."""

import argparse
import ctypes
import os
from pathlib import Path
import resource
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_lm_async_service import load_benchmark, read, require, verify_nccl_mapping, write
from validate_lm_moe_ep import model_identity, run_requests


ALLOCATION_BYTES = 128 * 1024 * 1024
ADDRESS_SPACE_HEADROOM = 32 * 1024 * 1024
I8_WORKLOADS = ((17, 1, 4), (129, 3, 4))


def allocation_failure(core, device, *, host_limit):
    previous = None
    if host_limit:
        used_kib = int(next(
            line.split()[1] for line in Path("/proc/self/status").read_text().splitlines()
            if line.startswith("VmSize:")
        ))
        previous = resource.getrlimit(resource.RLIMIT_AS)
        limit = used_kib * 1024 + ADDRESS_SPACE_HEADROOM
        require(previous[0] == resource.RLIM_INFINITY or previous[0] >= limit,
                "The process already has a lower address-space limit")
        resource.setrlimit(resource.RLIMIT_AS, (limit, previous[1]))
    try:
        core.empty([ALLOCATION_BYTES // 4], dtype=core.float32, device=device)
    except RuntimeError as error:
        require("allocate size-class block failed with error code 2" in str(error),
                f"Allocation failed for a different reason: {error}")
        return {"exception": type(error).__name__, "message": str(error), "requested_bytes": ALLOCATION_BYTES}
    finally:
        if previous is not None:
            resource.setrlimit(resource.RLIMIT_AS, previous)
    raise RuntimeError("The expected allocation failure was not returned")


def force_native_failure(job, benchmark):
    path = Path(job["injector"])
    require(benchmark.sha256_file(path) == job["injector_sha256"] and os.environ.get("LD_PRELOAD") == str(path),
            "The worker did not load the frozen fault injector")
    injector = ctypes.CDLL(str(path))
    injector.infiniops_test_arm_fault.argtypes = [ctypes.c_int]
    injector.infiniops_test_arm_fault.restype = ctypes.c_int
    injector.infiniops_test_fault_fired.argtypes = []
    injector.infiniops_test_fault_fired.restype = ctypes.c_int
    return injector


def verify_i8_model(job, benchmark, core, device):
    from infinilm.cache import StaticKVCacheConfig
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import InferEngine, read_hf_config
    from infinilm.modeling_utils import load_model_state_dict_by_file

    fixture = job["fixture"]
    model, lock = Path(fixture["path"]), Path(fixture["lock"])
    require(benchmark.sha256_file(lock) == fixture["lock_sha256"]
            and model_identity(model, lock, benchmark) == fixture["manifest_sha256"], "Unexpected I8 checkpoint")
    config = read_hf_config(str(model))
    require(config["model_type"] == "qwen3" and config["quantization_config"]["quant_method"] == "compressed-tensors",
            "Failure test requires the fixed I8 inference path")

    def cache(batch_size):
        return StaticKVCacheConfig(batch_size, 512)

    engine = InferEngine(str(model), device=device, distributed_config=DistConfig(1),
                         cache_config=cache(3), enable_graph_compiling=False, attention_backend="default",
                         weight_load_mode="sync")
    load_model_state_dict_by_file(engine, str(model), dtype=engine.dtype)
    if job["mode"] == "cuda-i8-healthy":
        return {"workloads": run_requests(engine, cache, core, benchmark, config, False, I8_WORKLOADS)}
    injector = force_native_failure(job, benchmark)
    require(injector.infiniops_test_arm_fault(2) == 1, "The I8 vendor call was not armed")
    try:
        run_requests(engine, cache, core, benchmark, config, False, I8_WORKLOADS)
    except RuntimeError as error:
        require(injector.infiniops_test_fault_fired() == 2 and "I8Gemm cublas error 13" in str(error),
                f"The I8 provider did not surface the injected execution error: {error}")
        return {"exception": type(error).__name__, "message": str(error), "injected": "cublasGemmEx"}
    raise RuntimeError("The I8 failure did not terminate the inference call")


def execute(job, benchmark):
    manifest = job["manifest"]
    wheel = Path(manifest["root"])
    benchmark.verify_wheel_tree(wheel, manifest)
    sys.path.insert(0, str(wheel))
    from infinilm import _core as core
    import numpy as np

    loaded = benchmark.loaded_identity(wheel, manifest["native_files"])
    runtime = job["runtime"]
    verify_nccl_mapping(loaded, runtime["nccl_library"], runtime["nccl_sha256"])
    ops = loaded["project"]["infinilm/_lib/libinfiniops.so"]
    mode = job["mode"]
    backend = "cpu" if mode.startswith("cpu-") else "cuda"
    device = core.device(backend, 0)
    observations = []
    if backend == "cuda":
        allowed = benchmark.verify_pid_evidence(runtime, job["python"])
        identity = benchmark.parse_process_identity(Path("/proc/self/status").read_text(),
                                                     os.readlink("/proc/self/ns/pid"), os.getpid())
        benchmark.verify_worker_namespace(identity, allowed)
        benchmark.observe_devices(runtime["visible_devices"], job["gpu_identity"], None, "before_worker", observations)
    core.set_device(device)
    value = np.arange(16, dtype=np.float32)
    require(np.array_equal(core.from_numpy(value, device=device).to_numpy(), value), "Normal tensor roundtrip failed")
    if mode == "cpu-oom":
        result = allocation_failure(core, device, host_limit=True)
    elif mode == "cuda-oom":
        injector = force_native_failure(job, benchmark)
        require(injector.infiniops_test_arm_fault(1) == 1, "The CUDA allocation was not armed")
        result = allocation_failure(core, device, host_limit=False)
        require(injector.infiniops_test_fault_fired() == 1, "The real allocation never entered the injected API")
        result["injected"] = "CUDA allocation"
    elif mode in {"cuda-i8-healthy", "cuda-i8-failure"}:
        result = verify_i8_model(job, benchmark, core, device)
    else:
        require(mode in {"cpu-healthy", "cuda-healthy"}, "Unknown failure-recovery mode")
        result = {"roundtrip": value.tolist()}
    if backend == "cuda":
        benchmark.observe_devices(runtime["visible_devices"], job["gpu_identity"], os.getpid(), "after_worker", observations)
    return {"status": "FAILURE_RECOVERY_WORKER_OBSERVED", "mode": mode, "result": result, "ops": ops,
            "pid": os.getpid(), "gpu_observations": observations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()
    job = read(args.job)
    write(Path(job["report"]), execute(job, load_benchmark(Path(job["runner"]))))


if __name__ == "__main__":
    main()
