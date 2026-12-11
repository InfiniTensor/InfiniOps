#!/usr/bin/env python3
"""Run a locked dense checkpoint through an installed, fixed InfiniLM wheel."""

import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conformance.runtime_libraries import mapped_runtime_paths, read_runtime_lock, verify_runtime_paths
from conformance.sources import manifest_digest, sha256_file, tree_manifest

PROMPT = (3, 5, 7, 9, 11, 13, 15)
SCREEN_WARMUP_REQUESTS = 5
SAMPLE_RANDOM_VALUES = (0.125, 0.375, 0.625, 0.875)
PAGED_BLOCK_SIZE = 256
PAGED_BLOCK_INDEX = 1
HYGON_DTK_CUDA_ROOT = Path("/opt/dtk/cuda/cuda")
HYGON_CUDART_SONAME = "libcudart.so.12"
HYGON_CUBLAS_SONAME = "libcublas.so.12"
HYGON_STACK_LIBRARIES = (HYGON_CUDART_SONAME, HYGON_CUBLAS_SONAME, "libinfinirt.so", "libinfiniccl.so")
NVIDIA_CUDART = Path("/usr/local/cuda-12.9/lib64/libcudart.so.12")
NVIDIA_CUDART_SHA256 = "256e6409e4f06f618e1fb53d4844a6b81cdded1013afa8ade40c22f99eb133b7"
FULL_PCI_BDF = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", re.IGNORECASE)


def generate_fixture(lm, directory, dtype="float16", max_position_embeddings=256):
    """Generate fresh nonproduction weights from the native CPU parameter shapes."""
    config = {
        "model_type": "llama", "vocab_size": 512, "hidden_size": 256,
        "intermediate_size": 512, "num_hidden_layers": 1,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
        "max_position_embeddings": max_position_embeddings, "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0, "hidden_act": "silu", "torch_dtype": dtype,
        "tie_word_embeddings": False, "attention_bias": False, "mlp_bias": False,
    }
    directory.mkdir()
    config_text = json.dumps(config)
    (directory / "config.json").write_text(config_text + "\n")
    core = lm._core
    engine = lm.InferEngine(config_text, lm.DistConfig([0]), core.Device.Type.CPU,
                            lm.StaticKVCacheConfig(1, 128), weight_load_mode="sync")
    rows = engine.state_dict()
    if len(rows) != 1 or not rows[0]:
        raise ValueError("Synthetic model requires a single native weight layout")
    seed = 20261120
    storage, code, label = (core.DataType.FLOAT16, "e", "F16") if dtype == "float16" else (
        core.DataType.FLOAT32, "f", "F32")
    header, chunks, offset = {}, [], 0
    for number, (name, tensor) in enumerate(sorted(rows[0].items())):
        if tensor.dtype != storage:
            raise ValueError(f"Unexpected native dtype for synthetic weight {name}")
        base = 1.0 if "norm" in name else 0.0
        data = struct.pack(f"<{tensor.numel()}{code}", *(
            base + ((i * 37 + number * 17 + seed) % 127 - 63) / 4096
            for i in range(tensor.numel())))
        header[name] = {"dtype": label, "shape": list(tensor.shape),
                        "data_offsets": [offset, offset + len(data)]}
        chunks.append(data)
        offset += len(data)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    with (directory / "model.safetensors").open("xb") as stream:
        stream.write(struct.pack("<Q", len(encoded)))
        stream.write(encoded)
        stream.writelines(chunks)
    files = tree_manifest(directory)
    (directory / "fixture.lock.json").write_text(
        json.dumps({"files": files, "manifest_sha256": manifest_digest(files)}, indent=2) + "\n")


def parameters(core, checkpoint):
    data = bytearray(checkpoint.read_bytes())
    header_size, = struct.unpack_from("<Q", data)
    start = 8 + header_size
    header = json.loads(data[8:start])
    storage = (ctypes.c_ubyte * len(data)).from_buffer(data)
    cpu = core.Device(core.Device.Type.CPU, 0)
    dtypes = {"F16": core.DataType.FLOAT16, "BF16": core.DataType.BFLOAT16,
              "F32": core.DataType.FLOAT32}
    result = {}
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        lo, hi = spec["data_offsets"]
        dtype = dtypes[spec["dtype"]]
        width = 4 if dtype == core.DataType.FLOAT32 else 2
        if min(lo, hi) < 0 or start + hi > len(data) or hi - lo != math.prod(spec["shape"]) * width:
            raise ValueError(f"Invalid checkpoint tensor extent for {name}")
        result[name] = core.from_blob(ctypes.addressof(storage) + start + lo, spec["shape"],
                                      dtype, cpu, storage)
    return result


def tensor_bytes(core, tensor, width):
    host = tensor.to(core.Device(core.Device.Type.CPU, 0))
    core.sync_device()
    return ctypes.string_at(host.data_ptr(), host.numel() * width)


def read_token(core, output):
    width = 8 if output.dtype == core.DataType.INT64 else 4
    return int.from_bytes(tensor_bytes(core, output, width)[:width], "little", signed=True)


def physical_pages(cache_length):
    count = (cache_length + PAGED_BLOCK_SIZE - 1) // PAGED_BLOCK_SIZE
    return tuple(PAGED_BLOCK_INDEX + 2 * page for page in range(count))


def request_metadata(core, past, count, pages=()):
    end = past + count
    metadata = {
        "position_ids": core.from_list([list(range(past, end))], core.DataType.INT64),
        "past_sequence_lengths": core.from_list([past], core.DataType.INT32),
        "total_sequence_lengths": core.from_list([end], core.DataType.INT32),
        "input_offsets": core.from_list([0, count], core.DataType.INT32),
        "cu_seqlens": core.from_list([0, end], core.DataType.INT32),
        "temperature": 0.0, "top_k": 1, "top_p": 1.0,
    }
    if pages:
        if end > len(pages) * PAGED_BLOCK_SIZE:
            raise ValueError("The single-sequence probe exceeded its reserved cache pages")
        slots = [pages[position // PAGED_BLOCK_SIZE] * PAGED_BLOCK_SIZE + position % PAGED_BLOCK_SIZE
                 for position in range(past, end)]
        metadata.update(
            block_tables=core.from_list([list(pages)], core.DataType.INT32),
            slot_mapping=core.from_list(slots, core.DataType.INT64),
        )
    return metadata


def cache_config(lm, cache_length, pages):
    if pages:
        return lm.PagedKVCacheConfig(pages[-1] + 1, PAGED_BLOCK_SIZE, 1)
    return lm.StaticKVCacheConfig(1, cache_length)


def screen_latency(lm, engine, args, prompt_tokens, pages, reference):
    """Record wall time for repeated requests in one process on the shared host."""
    core = lm._core
    samples = []
    expected_tokens = [row["token"] for row in reference]
    expected_reports = [row["execution_report"] for row in reference]
    for index in range(SCREEN_WARMUP_REQUESTS + args.screen_requests):
        cache = cache_config(lm, args.cache_length, pages)
        core.sync_device()
        start = perf_counter_ns()
        engine.reset_cache(cache)
        core.sync_device()
        reset_ns = perf_counter_ns() - start

        prompt = core.from_list([list(prompt_tokens)], core.DataType.INT64)
        prefill = lm.InferEngine.Input(input_ids=prompt, **request_metadata(core, 0, len(prompt_tokens), pages))
        decode = [request_metadata(core, len(prompt_tokens) + step, 1, pages) for step in range(args.decode_steps)]
        core.sync_device()
        start = perf_counter_ns()
        outputs = [engine.forward(prefill)]
        core.sync_device()
        split = perf_counter_ns()
        for metadata in decode:
            input_ids = outputs[-1].output_ids.view([1, 1])
            outputs.append(engine.forward(lm.InferEngine.Input(input_ids=input_ids, **metadata)))
        core.sync_device()
        end = perf_counter_ns()

        ids = [output.output_ids for output in outputs]
        if len({tensor.data_ptr() for tensor in ids}) != len(ids):
            raise ValueError("Native token output storage was reused during the timed request")
        if [read_token(core, tensor) for tensor in ids] != expected_tokens:
            raise ValueError("Timed request changed the validated greedy token sequence")
        if [dict(output.execution_report) for output in outputs] != expected_reports:
            raise ValueError("Timed request changed the validated execution path")
        samples.append({"warmup": index < SCREEN_WARMUP_REQUESTS, "reset_ns": reset_ns,
                        "prefill_ns": split - start, "decode_ns": end - split})
    return samples


def mapped_paths():
    return {Path(line.split(maxsplit=5)[-1]).resolve()
            for line in Path("/proc/self/maps").read_text().splitlines()
            if len(line.split(maxsplit=5)) == 6 and line.split(maxsplit=5)[-1].startswith("/")}


def verify_import(site):
    paths = mapped_paths()
    result = {}
    for name in ("libinfiniops.so", "libinfinirt.so", "libinfiniccl.so", "libinfinilm_runtime.so"):
        library = (site / "infinilm/_lib" / name).resolve()
        if {p for p in paths if p.name == name} != {library}:
            raise ValueError(f"InfiniLM did not load the intended wheel's {name}")
        result[name] = sha256_file(library)
    return result


def verify_cambricon_device(pci_bdf):
    runtime = ctypes.CDLL("libcnrt.so")
    runtime.cnrtGetDeviceCount.argtypes = (ctypes.POINTER(ctypes.c_uint),)
    runtime.cnrtDeviceGetPCIBusId.argtypes = (ctypes.c_char_p, ctypes.c_int, ctypes.c_int)
    count = ctypes.c_uint()
    address = ctypes.create_string_buffer(64)
    if runtime.cnrtGetDeviceCount(ctypes.byref(count)) != 0 or count.value != 1:
        raise ValueError("Cambricon probe requires exactly one visible MLU")
    if runtime.cnrtDeviceGetPCIBusId(address, len(address), 0) != 0 or address.value.decode().lower() != pci_bdf.lower():
        raise ValueError("The visible MLU is not the admitted physical device")


def verify_mapped_cuda_library(path, soname, label, locked_sha256):
    expected = path.resolve(strict=True)
    loaded = {mapped for mapped in mapped_paths()
              if mapped.name == soname or mapped.name.startswith(soname + ".")}
    if loaded != {expected}:
        raise ValueError(f"InfiniLM must load only the fixed {label} before device admission")
    digest = sha256_file(expected)
    if locked_sha256 is not None and digest != locked_sha256:
        raise ValueError(f"Loaded {label} differs from the locked binary")
    return expected, digest


def verify_cuda_runtime_device(runtime_path, index, pci_bdf, label, *, single=False, locked_sha256=None):
    expected, runtime_sha256 = verify_mapped_cuda_library(
        runtime_path, "libcudart.so", f"{label} CUDA runtime", locked_sha256,
    )
    runtime = ctypes.CDLL(str(expected))
    runtime.cudaGetDeviceCount.argtypes = (ctypes.POINTER(ctypes.c_int),)
    runtime.cudaGetDeviceCount.restype = ctypes.c_int
    runtime.cudaDeviceGetPCIBusId.argtypes = (ctypes.POINTER(ctypes.c_char), ctypes.c_int, ctypes.c_int)
    runtime.cudaDeviceGetPCIBusId.restype = ctypes.c_int
    count = ctypes.c_int()
    if runtime.cudaGetDeviceCount(ctypes.byref(count)) != 0 or not 0 <= index < count.value:
        raise ValueError(f"The selected {label} device index is not visible")
    if single and count.value != 1:
        raise ValueError(f"{label} probe requires exactly one visible device")
    address = ctypes.create_string_buffer(32)
    if (runtime.cudaDeviceGetPCIBusId(address, len(address), index) != 0
            or address.value.decode("ascii").lower() != pci_bdf.lower()):
        raise ValueError(f"The selected {label} device differs from the admitted PCI address")
    return {"visible_index": index, "pci_bdf": pci_bdf.lower(),
            "runtime_path": str(expected), "runtime_sha256": runtime_sha256}


def verify_hygon_device(index, pci_bdf, *, cuda_root, locked_sha256=None):
    return verify_cuda_runtime_device(
        cuda_root / "lib64" / HYGON_CUDART_SONAME, index, pci_bdf, "DTK",
        locked_sha256=locked_sha256,
    )


def load_hygon_stack_lock(path):
    data = path.read_bytes()
    lock = json.loads(data)
    if (not isinstance(lock, dict) or set(lock) != set(HYGON_STACK_LIBRARIES)
            or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
                   for value in lock.values())):
        raise ValueError("Hygon stack lock requires exact DTK CUDA runtime, BLAS, InfiniRT and InfiniCCL SHA-256 values")
    return lock, hashlib.sha256(data).hexdigest()


def verify_hygon_dependencies(wheel_libraries, lock, *, cuda_root):
    for name in ("libinfinirt.so", "libinfiniccl.so"):
        if wheel_libraries[name] != lock[name]:
            raise ValueError(f"Loaded {name} differs from the Hygon stack lock")
    path, digest = verify_mapped_cuda_library(
        cuda_root / "lib64" / HYGON_CUBLAS_SONAME, "libcublas.so", "DTK BLAS",
        lock[HYGON_CUBLAS_SONAME],
    )
    return {"blas_path": str(path), "blas_sha256": digest}


def load_native_weights(lm, engine, model):
    weights = parameters(lm._core, model / "model.safetensors")
    if set(weights) != set(engine.state_dict_keyname()):
        raise ValueError("This fixture requires a direct native weight mapping")
    engine.load_params(weights, strict=True)
    engine.process_weights_after_loading()
    return len(weights)


def verify_hygon_fixture_stack(args, libraries):
    stack, stack_hash = load_hygon_stack_lock(args.hygon_stack_lock)
    cuda_root = args.hygon_dtk_cuda_root
    blas = verify_hygon_dependencies(libraries, stack, cuda_root=cuda_root)
    runtime, runtime_digest = verify_mapped_cuda_library(
        cuda_root / "lib64" / HYGON_CUDART_SONAME, "libcudart.so", "DTK CUDA runtime",
        stack[HYGON_CUDART_SONAME],
    )
    return {"stack_lock_sha256": stack_hash, "runtime_path": str(runtime),
            "runtime_sha256": runtime_digest, **blas}


def finish_runtime_attestation(lock, lock_sha256, at_import):
    return {"lock_sha256": lock_sha256, "at_import": at_import,
            "after_execution": verify_runtime_paths(mapped_runtime_paths(), lock)}


def run(args):
    phase = "wheel_import"
    runtime_lock = None
    try:
        if args.device == "metax":
            import torch
            torch.set_num_threads(1)
            if torch.__version__ != "2.6.0+metax3.5.3.9" or not torch._C._GLIBCXX_USE_CXX11_ABI:
                raise ValueError("Unexpected vendor Torch environment")
        sys.path.insert(0, str(args.site))
        import _infinilm as lm
        extension = Path(lm.__file__).resolve()
        if extension.parent != args.site.resolve():
            raise ValueError("InfiniLM extension must come from the selected wheel")
        libraries = verify_import(args.site)
        if args.device == "hygon":
            extension_sha256 = sha256_file(extension)
            if args.hygon_runtime_lock is not None:
                phase = "verify_loaded_stack"
                runtime_lock_data = args.hygon_runtime_lock.read_bytes()
                runtime_lock = read_runtime_lock(runtime_lock_data)
                runtime_lock_sha256 = hashlib.sha256(runtime_lock_data).hexdigest()
                runtime_at_import = verify_runtime_paths(mapped_runtime_paths(), runtime_lock, allow_unloaded=True)
        if args.fixture_only:
            phase = "verify_loaded_stack"
            fixture_stack = verify_hygon_fixture_stack(args, libraries)
        core = lm._core
        phase = "fixture"
        if args.generate:
            generate_fixture(lm, args.model, args.fixture_dtype, max(256, args.cache_length))
        lock = json.loads((args.model / "fixture.lock.json").read_text())
        files = {name: digest for name, digest in tree_manifest(args.model).items()
                 if name != "fixture.lock.json"}
        if files != lock["files"] or manifest_digest(files) != lock["manifest_sha256"]:
            raise ValueError("Dense checkpoint differs from its lock")
        if args.fixture_only:
            phase = "cpu_fixture_load"
            config = (args.model / "config.json").read_text()
            engine = lm.InferEngine(config, lm.DistConfig([0]), core.Device.Type.CPU,
                                    lm.StaticKVCacheConfig(1, args.cache_length),
                                    weight_load_mode="sync")
            count = load_native_weights(lm, engine, args.model)
            if (verify_import(args.site) != libraries or sha256_file(extension) != extension_sha256
                    or verify_hygon_fixture_stack(args, libraries) != fixture_stack):
                raise ValueError("Selected wheel or DTK stack changed during fixture inspection")
            result = {
                "status": "HYGON_CPU_FIXTURE_VERIFIED", "locked_fixture": lock["manifest_sha256"],
                "libraries": libraries, "infinilm_extension_sha256": extension_sha256,
                "device_forward": False, "loaded_weights": count, **fixture_stack,
            }
            if runtime_lock is not None:
                phase = "verify_loaded_stack"
                result["runtime_attestation"] = finish_runtime_attestation(
                    runtime_lock, runtime_lock_sha256, runtime_at_import)
            print(json.dumps(result), flush=True)
            return
        admitted_device = None
        if args.device == "cambricon":
            verify_cambricon_device(args.cambricon_pci_bdf)
            device_type = core.Device.Type.CAMBRICON
        elif args.device == "ascend":
            if any(os.environ.get(name) for name in
                   ("ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES")):
                raise ValueError("Ascend probe requires physical device numbering")
            device_type = core.Device.Type.ASCEND
        elif args.device == "hygon":
            phase = "device_admission"
            stack_lock, stack_lock_sha256 = load_hygon_stack_lock(args.hygon_stack_lock)
            cuda_root = args.hygon_dtk_cuda_root
            blas = verify_hygon_dependencies(libraries, stack_lock, cuda_root=cuda_root)
            admitted_device = verify_hygon_device(
                args.gpu, args.hygon_pci_bdf, cuda_root=cuda_root,
                locked_sha256=stack_lock[HYGON_CUDART_SONAME],
            )
            admitted_device.update(blas, stack_lock_sha256=stack_lock_sha256)
            device_type = core.Device.Type.HYGON
        elif args.device == "nvidia":
            phase = "device_admission"
            admitted_device = verify_cuda_runtime_device(
                NVIDIA_CUDART, args.gpu, args.nvidia_pci_bdf, "NVIDIA", single=True,
                locked_sha256=NVIDIA_CUDART_SHA256,
            )
            device_type = core.Device.Type.NVIDIA
        else:
            device_type = core.Device.Type.METAX
            torch.cuda.set_device(args.gpu)
            if torch.cuda.get_device_name(args.gpu) != "MetaX C500":
                raise ValueError("Probe requires a MetaX C500")
        core.set_device(core.Device(device_type, args.gpu))

        phase = "engine"
        print("CREATE_ENGINE", flush=True)
        pages = physical_pages(args.cache_length) if args.paged else ()
        cache = cache_config(lm, args.cache_length, pages)
        backend = "paged-attn" if args.paged else "default"
        engine = lm.InferEngine((args.model / "config.json").read_text(), lm.DistConfig([args.gpu]),
                                device_type, cache, args.graph, attention_backend=backend,
                                weight_load_mode="sync")
        phase = "weights"
        count = load_native_weights(lm, engine, args.model)
        print(f"WEIGHTS_LOADED {count}", flush=True)

        phase = "prefill"
        prompt_tokens = [PROMPT[position % len(PROMPT)] for position in range(args.prompt_length)]
        current, past, results = prompt_tokens, 0, []
        captured_logits = []
        for step in range(args.decode_steps + 1):
            phase = "prefill" if step == 0 else "decode"
            end = past + len(current)
            print(phase.upper(), flush=True)
            metadata = request_metadata(core, past, len(current), pages)
            if args.sample:
                metadata.update(temperature=0.75, top_k=8, top_p=0.9,
                                random_values=[SAMPLE_RANDOM_VALUES[step % len(SAMPLE_RANDOM_VALUES)]])
            output = engine.forward(lm.InferEngine.Input(
                input_ids=core.from_list([current], core.DataType.INT64),
                **metadata))
            token = read_token(core, output.output_ids)
            floating = {core.DataType.FLOAT16: ("e", 2), core.DataType.FLOAT32: ("f", 4)}
            code, width = floating[output.logits.dtype]
            logits = tensor_bytes(core, output.logits, width)
            values = [x for x, in struct.iter_unpack("<" + code, logits)]
            if len(values) != 512 or not all(map(math.isfinite, values)) or not 0 <= token < len(values):
                raise ValueError("Expected a valid token and finite logits of the locked checkpoint")
            if args.logits_output:
                captured_logits.append(logits)
            greedy = max(range(len(values)), key=values.__getitem__)
            if args.sample:
                if values[token] < sorted(values, reverse=True)[metadata["top_k"] - 1]:
                    raise ValueError("Sampled token lies outside the request's top-k set")
            elif token != greedy:
                raise ValueError("Output does not match greedy logits of the locked checkpoint")
            results.append({"phase": phase, "token": token, "logits_sha256": hashlib.sha256(logits).hexdigest(),
                            "execution_report": dict(output.execution_report)})
            if args.sample:
                results[-1]["sampling"] = {name: metadata[name] for name in
                                           ("temperature", "top_k", "top_p", "random_values")}
                results[-1]["greedy_token"] = greedy
            print(json.dumps({"status": "STEP", **results[-1]}), flush=True)
            past, current = end, [token]
        report = {"status": "COMPLETED", "locked_fixture": lock["manifest_sha256"],
                  "libraries": libraries, "cache_length": args.cache_length, "cases": results}
        if admitted_device is not None:
            report["device_admission"] = admitted_device
        if args.paged:
            report["paged_block_size"] = PAGED_BLOCK_SIZE
            if len(pages) > 1:
                report["physical_pages"] = list(pages)
        if args.sample and not any(row["token"] != row["greedy_token"] for row in results):
            raise ValueError("The fixed sampling input did not exercise a non-greedy result")
        if args.screen_requests:
            phase = "latency_screen"
            report["screen_samples"] = screen_latency(lm, engine, args, prompt_tokens, pages, results)
        if args.device == "hygon":
            phase = "verify_loaded_stack"
            final_libraries = verify_import(args.site)
            if final_libraries != libraries or sha256_file(extension) != extension_sha256:
                raise ValueError("Selected InfiniLM native binary changed during execution")
            verify_hygon_dependencies(final_libraries, stack_lock, cuda_root=cuda_root)
            verify_mapped_cuda_library(
                cuda_root / "lib64" / HYGON_CUDART_SONAME, "libcudart.so", "DTK CUDA runtime",
                stack_lock[HYGON_CUDART_SONAME],
            )
            if runtime_lock is not None:
                report["runtime_attestation"] = finish_runtime_attestation(
                    runtime_lock, runtime_lock_sha256, runtime_at_import)
            report.update(infinilm_extension_sha256=extension_sha256, workload={
                "device": args.device, "prompt_length": args.prompt_length,
                "decode_steps": args.decode_steps, "graph_requested": args.graph,
                "paged": args.paged, "sample": args.sample,
            })
        if args.logits_output:
            phase = "write_logits"
            data = b"".join(captured_logits)
            with args.logits_output.open("xb") as stream:
                stream.write(data)
            report["logits_output"] = {"format": "<" + code, "shape": [len(results), len(values)],
                                       "sha256": hashlib.sha256(data).hexdigest()}
        print(json.dumps(report), flush=True)
    except Exception as error:
        print(json.dumps({"status": "FAILED", "phase": phase, "type": type(error).__name__,
                          "error": str(error)}), flush=True)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--device", choices=("metax", "cambricon", "ascend", "hygon", "nvidia"), default="metax")
    parser.add_argument("--cambricon-pci-bdf", help="PCI address of the only admitted MLU, exposed as GPU 0")
    parser.add_argument("--hygon-pci-bdf", help="Full PCI address of the admitted Hygon device")
    parser.add_argument("--hygon-stack-lock", type=Path, help="Shared fixed DTK, RT and CCL digest lock for both arms")
    parser.add_argument("--hygon-runtime-lock", type=Path,
                        help="Check named vendor mappings at import and after Hygon execution")
    parser.add_argument("--hygon-dtk-cuda-root", type=Path, default=HYGON_DTK_CUDA_ROOT,
                        help="Absolute DTK CUDA toolkit root shared by the build and both test arms")
    parser.add_argument("--nvidia-pci-bdf", help="Full PCI address of the single admitted NVIDIA device")
    parser.add_argument("--cache-length", type=int, choices=(128, 256, 512), default=128)
    parser.add_argument("--prompt-length", type=int, default=len(PROMPT),
                        help="repeat the fixed prompt up to the requested token count")
    parser.add_argument("--logits-output", type=Path, help="write the per-step logits to a new binary file")
    parser.add_argument("--decode-steps", type=int, default=1)
    parser.add_argument("--screen-requests", type=int, default=0,
                        help="collect warmup and stable latency samples in this process")
    parser.add_argument("--sample", action="store_true",
                        help="exercise non-greedy sampling with fixed per-step randomness")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--paged", action="store_true",
                        help="exercise the fixed LM's paged attention backend with odd-numbered physical pages")
    parser.add_argument("--generate", action="store_true", help="create a fresh synthetic checkpoint locally")
    parser.add_argument("--fixture-only", action="store_true",
                        help="verify a Hygon checkpoint through the wheel's CPU engine without device inference")
    parser.add_argument("--fixture-dtype", choices=("float16", "float32"), default="float16",
                        help="storage dtype to use when generating a new locked fixture")
    args = parser.parse_args()
    if args.fixture_only:
        if (args.device != "hygon" or args.gpu is not None or args.hygon_pci_bdf
                or args.graph or args.paged or args.sample or args.screen_requests or args.logits_output):
            parser.error("--fixture-only requires Hygon and omits accelerator and inference options")
    elif args.gpu is None:
        parser.error("--gpu is required for accelerator inference")
    if args.device == "cambricon" and (args.gpu != 0 or not args.cambricon_pci_bdf):
        parser.error("Cambricon requires GPU 0 and the admitted physical PCI address")
    if (args.device == "hygon" and not args.fixture_only
            and (args.gpu < 0 or not FULL_PCI_BDF.fullmatch(args.hygon_pci_bdf or ""))):
        parser.error("Hygon requires a nonnegative visible GPU index and a full PCI address")
    if args.device == "hygon" and args.hygon_stack_lock is None:
        parser.error("Hygon requires a frozen --hygon-stack-lock")
    if args.hygon_runtime_lock is not None and args.device != "hygon":
        parser.error("--hygon-runtime-lock requires --device hygon")
    if args.device == "hygon" and not args.hygon_dtk_cuda_root.is_absolute():
        parser.error("--hygon-dtk-cuda-root must be an absolute path")
    if args.device == "nvidia" and (args.gpu != 0 or not FULL_PCI_BDF.fullmatch(args.nvidia_pci_bdf or "")):
        parser.error("NVIDIA requires GPU 0 and the admitted physical PCI address")
    if not 1 <= args.prompt_length < args.cache_length:
        parser.error("--prompt-length must be positive and leave room for decoding")
    if not 1 <= args.decode_steps <= args.cache_length - args.prompt_length:
        parser.error("--decode-steps must fit after the prefill")
    if not 0 <= args.screen_requests <= 100:
        parser.error("--screen-requests must be between 0 and 100")
    if args.screen_requests and (args.generate or args.sample):
        parser.error("measure a locked checkpoint in greedy mode")
    run(args)
