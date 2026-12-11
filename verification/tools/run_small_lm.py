#!/usr/bin/env python3
"""Run synthetic real-checkpoint mechanisms through unchanged public LM APIs."""

from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from conformance.sources import (  # noqa: E402
    sha256_file,
    tree_manifest,
    manifest_digest,
    write_json_new,
    _safe_relative,
)
from small_lm_fixtures import (
    import_lm,
    execution_policy,
    media_specification,
    PAGED_FAMILIES,
    RECURRENT_FAMILIES,
    MROPE_FAMILIES,
    W4_FAMILIES,
)  # noqa: E402
from run_lm_model import mapped_libraries  # noqa: E402


def verify_fixture(root):
    locked = json.loads((root / "fixture.lock.json").read_text())
    actual = tree_manifest(root)
    actual.pop("fixture.lock.json")
    if (
        actual != locked["files"]
        or manifest_digest(actual) != locked["manifest_sha256"]
    ):
        raise ValueError("Synthetic checkpoint was modified")
    return {
        "manifest_sha256": manifest_digest(actual),
        "lock_sha256": sha256_file(root / "fixture.lock.json"),
    }


def validate_native_keys(parameters, schema):
    expected = set(schema["expected_native_weights"])
    derived = set(schema["derived_weights"])
    if not expected or expected & derived or set(parameters) != expected | derived:
        raise ValueError("Native parameter keys differ from frozen checkpoint schema")
    return {"checkpoint_native_keys": sorted(expected), "derived_keys": sorted(derived)}


def verify_wheel(wheel_root, wheel_report):
    frozen = json.loads(Path(wheel_report).read_text())
    if (
        frozen.get("status") != "BUILT_AND_IMPORTED"
        or frozen.get("lm_built") is not True
    ):
        raise ValueError("A successful original LM wheel build record is required")
    archive = Path(wheel_report).parent / "dist" / frozen["wheel"]["filename"]
    if sha256_file(archive) != frozen["wheel"]["wheel_sha256"]:
        raise ValueError("Selected wheel archive differs from frozen build")
    expected = {}
    with zipfile.ZipFile(archive) as wheel:
        for member in wheel.infolist():
            if member.is_dir():
                continue
            relative = _safe_relative(member.filename).as_posix()
            if relative in expected:
                raise ValueError("Duplicate wheel member")
            expected[relative] = hashlib.sha256(wheel.read(member)).hexdigest()
    actual = tree_manifest(wheel_root)
    if actual != expected:
        raise ValueError("Extracted wheel tree differs from frozen archive")
    native = frozen["wheel"]["native_files"]
    if not native or any(
        expected.get(name) != digest for name, digest in native.items()
    ):
        raise ValueError("Selected wheel native byte mismatch")
    return frozen, {
        "file_count": len(actual),
        "manifest_sha256": manifest_digest(actual),
    }


def state_arguments(family, past, count):
    if family not in PAGED_FAMILIES:
        return {}
    if past < 0 or count < 1 or past + count > 256:
        raise ValueError("Fixture request exceeds its single paged block")
    # Match the original generate() protocol: row 0 is the zero initial
    # recurrent state, row 1 belongs to this request; its KV page is block 0.
    result = {
        "block_tables": ([[0]], "int32"),
        "slot_mapping": (list(range(past, past + count)), "int64"),
    }
    if family in RECURRENT_FAMILIES:
        result.update(
            mamba_init_state_indices=([0 if past == 0 else 1], "int32"),
            mamba_final_state_indices=([1], "int32"),
        )
    return result


def validate_media(schema):
    expected = media_specification(schema["family"])
    actual = schema.get("media_input")
    if expected is None:
        if actual is not None:
            raise ValueError("Text-only fixture cannot claim visual input")
    elif (
        not isinstance(actual, dict)
        or any(actual.get(k) != v for k, v in expected.items())
        or not all(actual.get(k) for k in ("sha256", "raw_sha256"))
    ):
        raise ValueError("Required real visual input metadata is missing or changed")
    return actual


def target_fixture(root, schema):
    specification = schema.get("target_fixture")
    if schema["family"] != "minicpm_eagle_target":
        if specification is not None:
            raise ValueError("Unexpected target-model fixture")
        return None
    if not isinstance(specification, dict) or (
        specification.get("directory") != "target-model"
        or specification.get("family") != "minicpm4_mup"
    ):
        raise ValueError("Eagle requires the frozen real MiniCPM4 target checkpoint")
    path = root / "target-model"
    verified = verify_fixture(path)
    if verified["lock_sha256"] != specification.get("lock_sha256"):
        raise ValueError("Target checkpoint lock changed")
    child = json.loads((path / "fixture-schema.json").read_text())
    if child["family"] != "minicpm4_mup":
        raise ValueError("Target checkpoint family changed")
    return path, child, verified


def run(fixture, wheel_root, wheel_report, output, label, *, device_type="cuda",
        device_index=0, weights_only=False):
    import numpy as np

    fixture, wheel_root, output = map(Path, (fixture, wheel_root, output))
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "format_version": 1,
        "label": label,
        "status": "FAILED",
        "sdk_qualified": False,
        "scope": "Synthetic production model mechanism, TP1 eager; not pretrained quality or general model acceptance",
        "fixture": str(fixture),
        "wheel_root": str(wheel_root),
        "device": {"type": device_type, "index": device_index},
        "stage": "verify_inputs",
        "errors": [],
    }
    try:
        report["fixture_before"] = verify_fixture(fixture)
        schema = json.loads((fixture / "fixture-schema.json").read_text())
        target = target_fixture(fixture, schema)
        policy = execution_policy(schema["family"])
        if schema.get("execution", policy) != policy:
            raise ValueError(
                "Checkpoint execution policy differs from its frozen family"
            )
        report["execution"] = policy
        media = validate_media(schema)
        pixels = None
        if media:
            pixels = np.load(fixture / media["file"], allow_pickle=False)
            if (
                list(pixels.shape) != media["shape"]
                or str(pixels.dtype) != media["dtype"]
                or sha256_file(fixture / media["file"]) != media["sha256"]
                or hashlib.sha256(pixels.tobytes()).hexdigest() != media["raw_sha256"]
            ):
                raise ValueError("Actual pixels differ from frozen visual input")
        report["media_input"] = media
        frozen, wheel_tree = verify_wheel(wheel_root, wheel_report)
        native = frozen["wheel"]["native_files"]
        report["wheel_tree_before"] = wheel_tree
        report.update(
            family=schema["family"],
            wheel_sha256=frozen["wheel"]["wheel_sha256"],
            wheel_report_sha256=sha256_file(wheel_report),
            runner_sha256=sha256_file(Path(__file__).resolve()),
        )
        if device_type == "metax":
            # The fixed linked MetaX SDK is qualified in a vendor Torch host.
            import torch

            if (torch.__version__ != "2.6.0+metax3.5.3.9"
                    or not torch._C._GLIBCXX_USE_CXX11_ABI
                    or torch.cuda.is_initialized()):
                raise ValueError("Unexpected MetaX Torch host")
            torch.set_num_threads(1)
        core, Cache, Dist, Engine = import_lm(wheel_root)
        from infinilm.cache.cache import PagedKVCacheConfig
        from infinilm.modeling_utils import load_model_state_dict_by_file

        if device_type == "metax":
            report["loaded_project_libraries_at_import"] = mapped_libraries(
                wheel_root, native, (),
            )["project"]
        report["stage"] = "audit_cpu_weights"
        def cache_config():
            if policy["cache"] == "paged":
                return PagedKVCacheConfig(
                    num_blocks=8, block_size=256, max_batch_size=1
                )
            return Cache(max_batch_size=1, max_cache_len=256)

        report["cache"] = (
            {
                "type": "paged",
                "num_blocks": 8,
                "block_size": 256,
                **({"state_row": 1} if policy["mamba_state_indices"] else {}),
            }
            if policy["cache"] == "paged"
            else {"type": "static", "max_cache_len": 256}
        )
        # Native GPU parameters are worker-owned and cannot lawfully be copied
        # by the caller. Verify the original checkpoint transformations through
        # a separate CPU engine, then use the unmodified GPU loader/finalizer.
        core.set_device(core.device("cpu"))
        audit_engine = Engine(
            str(fixture),
            device=core.device("cpu"),
            distributed_config=Dist(1),
            cache_config=cache_config()
            if schema["family"] == "kimi3_mla_dense"
            else Cache(max_batch_size=1, max_cache_len=256),
            attention_backend="paged-attn"
            if schema["family"] == "kimi3_mla_dense"
            else "default",
            enable_graph_compiling=False,
            weight_load_mode="sync",
            pre_transpose=False,
            kv_cache_dtype=policy["kv_cache_dtype"],
            use_mla=policy.get("use_mla", False),
        )
        report["cpu_weight_audit"] = policy["cpu_weight_audit"]
        if schema["family"] in W4_FAMILIES:
            # Original W4 finalization is intentionally NVIDIA-only. Audit raw
            # checkpoint publication through the unchanged public CPU load API,
            # before that GPU-only stage. This is not CPU W4 execution/fallback.
            # The real GPU engine below still uses the complete original loader
            # transaction, including its required-key checks and W4 publication.
            if schema["checkpoint_transforms"]:
                raise ValueError("Raw W4 audit cannot bypass checkpoint remapping")
            from infinilm.modeling_utils import _load_checkpoint_shard
            from safetensors.numpy import load_file

            raw_arrays = load_file(str(fixture / "model.safetensors"))
            if set(raw_arrays) != set(schema["raw_weights"]):
                raise ValueError("W4 checkpoint keys differ from frozen raw schema")
            raw_checked = {}
            for name, array in raw_arrays.items():
                expected = schema["raw_weights"][name]
                digest = hashlib.sha256(array.tobytes(order="C")).hexdigest()
                if (
                    list(array.shape) != expected["shape"]
                    or str(array.dtype) != expected["dtype"]
                    or digest != expected["sha256"]
                ):
                    raise ValueError(
                        "W4 checkpoint bytes differ from frozen raw schema: " + name
                    )
                raw_checked[name] = digest
            report["raw_checkpoint_weights_verified"] = raw_checked
            del raw_arrays

            raw = _load_checkpoint_shard(
                str(fixture / "model.safetensors"), None, (), raw=True
            )
            if set(raw) != set(schema["expected_native_weights"]):
                raise ValueError("W4 raw checkpoint keys differ from native schema")
            audit_engine.load_state_dict(raw, strict=True)
            del raw
        else:
            load_model_state_dict_by_file(
                audit_engine, str(fixture), dtype=audit_engine.dtype
            )
        parameters = audit_engine.state_dict()[0]
        report["native_key_audit"] = validate_native_keys(parameters, schema)
        checked, metadata = {}, {}
        for name, expected in schema["expected_native_weights"].items():
            if schema["family"] in W4_FAMILIES:
                from infinilm._core.utils import infinicore_to_numpy_dtype

                tensor = core.Tensor(parameters[name])
                actual = {
                    "shape": list(tensor.shape),
                    "strides": list(tensor.strides),
                    "dtype": str(np.dtype(infinicore_to_numpy_dtype(tensor.dtype))),
                }
                if (
                    tensor.device.type != "cpu"
                    or actual != schema["native_layouts"][name]
                ):
                    raise ValueError(
                        "Public W4 loaded parameter metadata differs: " + name
                    )
                metadata[name] = actual
                continue
            array = core.Tensor(parameters[name]).to_numpy()
            digest = hashlib.sha256(array.tobytes(order="C")).hexdigest()
            if (
                list(array.shape) != expected["shape"]
                or str(array.dtype) != expected["dtype"]
                or digest != expected["sha256"]
            ):
                raise ValueError(
                    "Original checkpoint transform differs from expected tensor: "
                    + name
                )
            checked[name] = digest
        report["cpu_post_load_native_weights_verified"] = (
            None if schema["family"] in W4_FAMILIES else checked
        )
        if schema["family"] in W4_FAMILIES:
            report["cpu_loaded_parameter_metadata_verified"] = metadata
            report["cpu_post_load_byte_audit_limitation"] = (
                "Not verified: original public to_numpy requests worker-owned contiguous execution for strided W4 parameters. No pointer or private-thread access attempted."
            )
        report["gpu_weight_readback"] = (
            "Not attempted: native parameters belong to worker threads"
        )
        report["derived_weights"] = schema["derived_weights"]
        del parameters, audit_engine
        target_engine = None
        if target:
            target_path, target_schema, target_verified = target
            target_audit = Engine(
                str(target_path),
                device=core.device("cpu"),
                distributed_config=Dist(1),
                cache_config=Cache(max_batch_size=1, max_cache_len=256),
                enable_graph_compiling=False,
                weight_load_mode="sync",
                pre_transpose=False,
            )
            load_model_state_dict_by_file(
                target_audit, str(target_path), dtype=target_audit.dtype
            )
            target_parameters = target_audit.state_dict()[0]
            target_keys = validate_native_keys(target_parameters, target_schema)
            checked_target = {}
            for name, expected in target_schema["expected_native_weights"].items():
                array = core.Tensor(target_parameters[name]).to_numpy()
                digest = hashlib.sha256(array.tobytes(order="C")).hexdigest()
                if (
                    list(array.shape) != expected["shape"]
                    or str(array.dtype) != expected["dtype"]
                    or digest != expected["sha256"]
                ):
                    raise ValueError("Target checkpoint loaded bytes differ: " + name)
                checked_target[name] = digest
            report["target_model"] = {
                "family": target_schema["family"],
                "fixture": str(target_path),
                "fixture_before": target_verified,
                "native_key_audit": target_keys,
                "cpu_post_load_native_weights_verified": checked_target,
                "scope": schema["target_fixture"]["scope"],
            }
            del target_parameters, target_audit
        if weights_only:
            report.update(
                scope="Synthetic checkpoint through the original CPU weight loader",
                device={"type": "cpu", "index": 0},
                device_forward_executed=False,
                wheel_tree_after=verify_wheel(wheel_root, wheel_report)[1],
                loaded_libraries=mapped_libraries(wheel_root, native),
                fixture_after=verify_fixture(fixture),
                stage="done",
                status="SYNTHETIC_MECHANISM_CPU_WEIGHTS_VERIFIED",
            )
            write_json_new(output / "report.json", report)
            return report
        report["stage"] = "admit_device"
        if device_type == "metax":
            if any(os.environ.get(key) for key in ("MACA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")):
                raise ValueError("MetaX conformance requires physical device numbering")
            torch.cuda.set_device(device_index)
            if torch.cuda.get_device_name(device_index) != "MetaX C500":
                raise ValueError("Expected the admitted MetaX C500")
        selected_device = core.device(device_type, device_index)
        distribution = Dist(1) if device_index == 0 else Dist(tp_device_ids=[device_index])
        core.set_device(selected_device)
        report["stage"] = "create_device_model"
        if target:
            target_engine = Engine(
                str(target_path),
                device=selected_device,
                distributed_config=distribution,
                cache_config=Cache(max_batch_size=1, max_cache_len=256),
                enable_graph_compiling=False,
                weight_load_mode="sync",
                pre_transpose=False,
            )
            load_model_state_dict_by_file(
                target_engine, str(target_path), dtype=target_engine.dtype
            )
            validate_native_keys(target_engine.state_dict()[0], target_schema)
            report["target_model"]["gpu_original_loader_and_finalizer_completed"] = True
        engine = Engine(
            str(fixture),
            device=selected_device,
            distributed_config=distribution,
            cache_config=cache_config(),
            attention_backend=policy["attention_backend"],
            enable_graph_compiling=False,
            weight_load_mode="sync",
            pre_transpose=False,
            kv_cache_dtype=policy["kv_cache_dtype"],
            use_mla=policy.get("use_mla", False),
        )
        report["stage"] = "load_and_finalize_device_weights"
        load_model_state_dict_by_file(engine, str(fixture), dtype=engine.dtype)
        validate_native_keys(engine.state_dict()[0], schema)
        report["gpu_original_loader_and_finalizer_completed"] = True
        has_logits = policy["full_logits"]
        report["output_evidence"] = (
            "Full logits, greedy token IDs and native execution report"
            if has_logits
            else "Token IDs only: fixed public forward_raw lacks mamba state indices; public forward discards logits/report"
        )
        print("ORIGINAL_CHECKPOINT_LOAD_AND_FINALIZE_COMPLETED", flush=True)
        report["stage"] = "run_device_forward"
        prompt = [1, 7, 13, 23, 42, 17]
        sessions = []
        for session in range(2):
            if session:
                engine.reset_cache(cache_config())
                if target_engine:
                    target_engine.reset_cache(
                        Cache(max_batch_size=1, max_cache_len=256)
                    )
            current, past, steps = list(prompt), 0, []
            for index in range(8):
                count = len(current)
                state = state_arguments(schema["family"], past, count)
                state = {
                    name: core.from_list(value, dtype=getattr(core, dtype))
                    for name, (value, dtype) in state.items()
                }
                positions = list(range(past, past + count))
                position_input = (
                    [positions] * 3
                    if schema["family"] in MROPE_FAMILIES
                    else positions
                    if state
                    else [positions]
                )
                arguments = dict(
                    input_ids=core.from_list([current], dtype=core.int64),
                    position_ids=core.from_list(position_input, dtype=core.int64),
                    past_kv_lengths=core.from_list([past], dtype=core.int32),
                    total_kv_lengths=core.from_list([past + count], dtype=core.int32),
                    input_offsets=core.from_list([0, count], dtype=core.int32),
                    cu_seqlens=core.from_list([0, past + count], dtype=core.int32),
                    temperature=0.0,
                    top_k=1,
                    top_p=1.0,
                    **state,
                )
                if schema["family"] == "ernie_text_dense":
                    # Original ERNIE grouped RoPE uses B,S,3; Qwen uses 3,S.
                    arguments["position_ids"] = core.from_numpy(
                        np.asarray([[[p, p, p] for p in positions]], dtype=np.int64)
                    )
                if media and index == 0:
                    arguments.update(
                        pixel_values=[core.from_numpy(pixels)],
                        image_bound=[
                            core.from_numpy(
                                np.asarray(media["image_bound"], dtype=np.int64)
                            )
                        ],
                        tgt_sizes=[
                            core.from_list(media["tgt_sizes"], dtype=core.int64)
                        ],
                        image_req_ids=media["image_req_ids"],
                    )
                hidden_record = None
                if target_engine:
                    target_output = target_engine.forward_raw(
                        sample_all_positions=True, **arguments
                    )
                    hidden = target_output["hidden_states"]
                    hidden_array = hidden.to_numpy()
                    if (
                        list(hidden_array.shape) != [1, count, 256]
                        or not np.isfinite(hidden_array).all()
                        or not np.any(hidden_array)
                    ):
                        raise ValueError(
                            "Real target did not return finite nonzero full hidden states"
                        )
                    hidden_name = f"session-{session}-target-hidden-{index:03d}.npy"
                    np.save(output / hidden_name, hidden_array, allow_pickle=False)
                    hidden_record = {
                        "file": hidden_name,
                        "sha256": sha256_file(output / hidden_name),
                        "shape": list(hidden_array.shape),
                        "dtype": str(hidden_array.dtype),
                        "nonzero": True,
                        "source": "Unmodified MiniCPM4 public forward_raw output hidden_states",
                    }
                    arguments["target_hidden_states"] = hidden
                if has_logits:
                    result = engine.forward_raw(sample_all_positions=False, **arguments)
                    logits = result["logits"].to_numpy().astype(np.float32)
                    logits = logits.reshape(-1, logits.shape[-1])[-1].copy()
                    token = int(result["output_ids"].to_numpy().reshape(-1)[0])
                    if not np.isfinite(logits).all() or token != int(np.argmax(logits)):
                        raise ValueError(
                            "Nonfinite or non-greedy synthetic model result"
                        )
                    name = f"session-{session}-logits-{index:03d}.npy"
                    np.save(output / name, logits, allow_pickle=False)
                    step = {
                        "index": index,
                        "token_id": token,
                        "logits_file": name,
                        "logits_sha256": sha256_file(output / name),
                        "execution_report": dict(result["execution_report"]),
                    }
                else:
                    token = int(engine.forward(**arguments).to_numpy().reshape(-1)[0])
                    if not 0 <= token < 512:
                        raise ValueError(
                            "Public forward returned an invalid fixture token"
                        )
                    step = {
                        "index": index,
                        "token_id": token,
                        "logits_file": None,
                        "logits_sha256": None,
                        "execution_report": None,
                    }
                steps.append(step)
                if hidden_record:
                    step["target_hidden_states"] = hidden_record
                step["visual_input_supplied"] = bool(media and index == 0)
                print(
                    "STEP_JSON=" + json.dumps({"session": session, **step}), flush=True
                )
                past += count
                current = [token]
            sessions.append(
                {
                    "session": session,
                    "prompt_token_ids": prompt,
                    "generated_token_ids": [s["token_id"] for s in steps],
                    "steps": steps,
                }
            )
        reset_equal = all(
            a["token_id"] == b["token_id"]
            for a, b in zip(sessions[0]["steps"], sessions[1]["steps"])
        )
        logits_equal = (
            all(
                a["logits_sha256"] == b["logits_sha256"]
                for a, b in zip(sessions[0]["steps"], sessions[1]["steps"])
            )
            if has_logits
            else None
        )
        if not reset_equal or logits_equal is False:
            raise ValueError("Repeated request differs after original cache reset")
        if target:
            report["target_model"]["fixture_after"] = verify_fixture(target_path)
            report["target_model"]["cache_reset_hidden_states_bitwise_equal"] = all(
                a["target_hidden_states"]["sha256"]
                == b["target_hidden_states"]["sha256"]
                for a, b in zip(sessions[0]["steps"], sessions[1]["steps"])
            )
            if not report["target_model"]["cache_reset_hidden_states_bitwise_equal"]:
                raise ValueError("Target hidden states differ after original reset")
        report["stage"] = "verify_outputs"
        report["wheel_tree_after"] = verify_wheel(wheel_root, wheel_report)[1]
        if device_type == "metax":
            library_maps = mapped_libraries(
                wheel_root, native, ("libmcruntime.so", "libmcblas.so", "libmccl.so",
                                     "libmccompiler.so", "libmcFlashAttn.so",
                                     "flash_attn_2_cuda.", "libcudart.so",
                                     "libcublas.so", "libcuda.so", "libnccl.so"),
            )
        else:
            library_maps = mapped_libraries(wheel_root, native)
        report.update(
            sessions=sessions,
            cache_reset_token_ids_equal=reset_equal,
            cache_reset_logits_bitwise_equal=logits_equal,
            loaded_libraries=library_maps,
            fixture_after=verify_fixture(fixture),
            stage="done",
            status="SYNTHETIC_MECHANISM_BASELINE_RECORDED"
            if label == "baseline"
            else "SYNTHETIC_MECHANISM_CANDIDATE_RECORDED",
        )
    except Exception as error:
        report["status"] = "FAILED"
        report["error_type"] = type(error).__name__
        report["errors"].append(str(error))
        traceback.print_exc()
    write_json_new(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "wheel-root", "wheel-report", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--label", choices=("baseline", "candidate"), required=True)
    parser.add_argument("--device", choices=("cuda", "metax"), default="cuda")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--weights-only", action="store_true",
                        help="verify original CPU checkpoint loading without a forward")
    args = parser.parse_args()
    if args.gpu < 0 or (args.device == "cuda" and args.gpu != 0):
        parser.error("Use logical CUDA index 0 or an admitted physical MetaX index")
    if hasattr(os, "sched_getaffinity"):
        available = sorted(os.sched_getaffinity(0) - {0})
        if not available:
            raise ValueError("No non-performance CPU available")
        os.sched_setaffinity(0, {available[0]})
    result = run(
        args.fixture, args.wheel_root, args.wheel_report, args.output, args.label,
        device_type=args.device, device_index=args.gpu, weights_only=args.weights_only,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "errors": result["errors"],
                "sdk_qualified": False,
            }
        )
    )
    return 0 if result["status"] != "FAILED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
