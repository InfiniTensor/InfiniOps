#!/usr/bin/env python3
"""Prepare deterministic real checkpoints using an unchanged LM's native layouts.

Synthetic weights exercise production mechanisms, never model quality. The
checkpoint excludes derived expert stores and uses the original loader remaps.
"""

from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conformance.sources import (  # noqa: E402
    sha256_file,
    tree_manifest,
    manifest_digest,
    write_json_new,
)

FAMILIES = (
    "moe",
    "gated_delta",
    "mamba",
    "mistral_window",
    "gpt2",
    "qwen3_paged",
    "qwen3_flash",
    "qwen3_i8",
    "qwen3_awq",
    "qwen3_gptq",
    "qwen3_vl_text",
    "qwen3_kv_i8",
    "minicpmv_pixels",
    "llama",
    "qwen2_bias",
    "internlm3",
    "fm9g_mup",
    "minicpm4_mup",
    "baichuan_fused",
    "baichuan2_normalized_head",
    "glm4_fused",
    "chatglm_fused",
    "deepseek_dense",
    "qwen3_fp32",
    "deepseek_v2_attention",
    "deepseek_v2_mla",
    "deepseek_v2_routed_shared",
    "moe_sigmoid",
    "moe_fused_gate",
    "qwen35_text",
    "qwen35_moe_text",
    "ernie_text_dense",
    "kimi25_text_dense",
    "kimi3_mla_dense",
    "videonsa_static",
    "minicpm_eagle_target",
)
W4_FAMILIES = {"qwen3_awq", "qwen3_gptq"}
BAICHUAN_FAMILIES = {"baichuan_fused", "baichuan2_normalized_head"}
QWEN35_FAMILIES = {"qwen35_text", "qwen35_moe_text"}
RECURRENT_FAMILIES = {"gated_delta"} | QWEN35_FAMILIES
PAGED_FAMILIES = RECURRENT_FAMILIES | {"qwen3_paged", "qwen3_flash", "kimi3_mla_dense"}
MROPE_FAMILIES = QWEN35_FAMILIES | {"ernie_text_dense", "videonsa_static"}
SEED = 20261101


def configuration(family):
    if family not in FAMILIES:
        raise ValueError("Unsupported synthetic fixture family")
    common = {
        "model_type": "qwen3_moe",
        "vocab_size": 512,
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "hidden_act": "silu",
        "torch_dtype": "float16",
        "attention_bias": False,
        "mlp_bias": False,
        "tie_word_embeddings": False,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 256,
        "norm_topk_prob": True,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
    }
    if family == "gated_delta":
        common.update(
            model_type="qwen3_next",
            layer_types=["linear_attention", "full_attention"],
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=64,
            linear_value_head_dim=64,
            linear_conv_kernel_dim=4,
            shared_expert_intermediate_size=256,
        )
    if family == "mamba":
        return {
            "model_type": "mamba",
            "vocab_size": 512,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "state_size": 16,
            "conv_kernel": 4,
            "time_step_rank": 4,
            "hidden_act": "silu",
            "torch_dtype": "float32",
            "max_position_embeddings": 512,
            "layer_norm_epsilon": 1e-5,
            "rms_norm_eps": 1e-5,
            "residual_in_fp32": True,
            "tie_word_embeddings": False,
            "use_bias": False,
            "use_conv_bias": True,
        }
    if family not in {"moe", "gated_delta", "mamba", "moe_sigmoid", "moe_fused_gate"}:
        common = {
            key: value
            for key, value in common.items()
            if key
            not in {
                "num_experts",
                "num_experts_per_tok",
                "moe_intermediate_size",
                "norm_topk_prob",
                "decoder_sparse_step",
                "mlp_only_layers",
            }
        }
        common["model_type"] = "qwen3"
    if family == "mistral_window":
        common.update(model_type="mistral", sliding_window=4)
    elif family == "gpt2":
        common.update(
            model_type="gpt2",
            n_inner=512,
            activation_function="gelu_new",
            layer_norm_epsilon=1e-5,
            num_key_value_heads=4,
        )
    elif family == "qwen3_i8":
        common["quantization_config"] = {
            "quant_method": "compressed-tensors",
            "format": "int-quantized",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 8,
                        "type": "int",
                        "strategy": "channel",
                        "symmetric": True,
                        "dynamic": False,
                    },
                    "input_activations": {
                        "num_bits": 8,
                        "type": "int",
                        "strategy": "token",
                        "symmetric": True,
                        "dynamic": True,
                    },
                }
            },
        }
    elif family in W4_FAMILIES:
        common["quantization_config"] = {
            "quant_method": "awq" if family == "qwen3_awq" else "gptq",
            "bits": 4,
            "group_size": 128,
            "modules_to_not_convert": ["lm_head"],
            **(
                {"version": "GEMM", "zero_point": True}
                if family == "qwen3_awq"
                else {"sym": True, "checkpoint_format": "gptq", "desc_act": False}
            ),
        }
    elif family == "qwen3_vl_text":
        common["model_type"] = "qwen3_vl_text"
        return {
            "model_type": "qwen3_vl",
            "torch_dtype": "float16",
            "text_config": common,
        }
    elif family == "minicpmv_pixels":
        common.update(
            model_type="minicpmv",
            query_num=4,
            drop_vision_last_layer=False,
            vision_config={
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "image_size": 28,
                "patch_size": 14,
                "hidden_act": "gelu_tanh",
                "layer_norm_eps": 1e-6,
            },
        )
    elif family in {"llama", "internlm3"}:
        common["model_type"] = family
    elif family == "qwen2_bias":
        common.update(
            model_type="qwen2", attention_bias=True, attention_output_bias=False
        )
    elif family in {"fm9g_mup", "minicpm4_mup"}:
        common.update(
            model_type="fm9g" if family == "fm9g_mup" else "minicpm4",
            scale_depth=0.5,
            dim_model_base=128,
            scale_emb=2.0,
        )
    elif family == "minicpm_eagle_target":
        common.update(model_type="minicpm_eagle", scale_depth=0.5, dim_model_base=128)
    elif family in BAICHUAN_FAMILIES:
        common.update(model_type="baichuan", num_key_value_heads=4)
        if family == "baichuan2_normalized_head":
            # The original loader identifies Baichuan2 by its exact vocabulary.
            common.update(vocab_size=125696, hidden_size=64, intermediate_size=128,
                          num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1)
    elif family == "glm4_fused":
        common.update(model_type="glm4", attention_bias=True)
    elif family == "chatglm_fused":
        common.update(
            model_type="chatglm", attention_bias=True, partial_rotary_factor=0.5
        )
        for native, raw in {
            "num_hidden_layers": "num_layers",
            "num_key_value_heads": "multi_query_group_num",
            "head_dim": "kv_channels",
            "rms_norm_eps": "layernorm_epsilon",
            "max_position_embeddings": "seq_length",
            "intermediate_size": "ffn_hidden_size",
            "vocab_size": "padded_vocab_size",
        }.items():
            common[raw] = common.pop(native)
    elif family == "deepseek_dense":
        common.update(
            model_type="deepseek", n_routed_experts=None, n_shared_experts=None
        )
    elif family == "qwen3_fp32":
        common["torch_dtype"] = "float32"
    elif family in {"deepseek_v2_attention", "deepseek_v2_mla", "deepseek_v2_routed_shared"}:
        common.update(
            model_type="deepseek_v2",
            num_key_value_heads=4,
            q_lora_rank=0 if family == "deepseek_v2_mla" else 64,
            kv_lora_rank=64,
            qk_nope_head_dim=32,
            qk_rope_head_dim=32,
            v_head_dim=32,
            n_routed_experts=0,
            n_shared_experts=0,
        )
        if family == "deepseek_v2_routed_shared":
            common.update(
                first_k_dense_replace=1,
                moe_layer_freq=1,
                n_routed_experts=4,
                n_shared_experts=1,
                num_experts_per_tok=2,
                moe_intermediate_size=256,
                norm_topk_prob=True,
                scoring_func="softmax",
                topk_method="greedy",
            )
    elif family == "moe_sigmoid":
        common.update(
            moe_router_backend="sigmoid",
            e_score_correction_bias=True,
            norm_topk_prob=True,
        )
    elif family == "moe_fused_gate":
        common.update(
            moe_router_backend="fused_gate",
            e_score_correction_bias=True,
            num_expert_group=2,
            topk_group=1,
            num_fused_shared_experts=0,
            routed_scaling_factor=1.5,
            apply_routed_scaling_factor_on_output=False,
        )
    elif family in {"ernie_text_dense", "videonsa_static"}:
        common.update(
            model_type="ernie4_5_moe_vl"
            if family == "ernie_text_dense"
            else "videonsa",
            position_id_axes=3,
            rope_scaling={"rope_type": "default", "mrope_section": [8, 12, 12]},
        )
        if family == "ernie_text_dense":
            common.update(use_moe=False, moe_num_experts=4, moe_k=2)
            common["rope_scaling"]["mrope_section"] = [8, 8, 16]
        else:
            common["vision_config"] = {
                "depth": 1,
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_heads": 2,
                "out_hidden_size": 256,
                "in_channels": 3,
                "temporal_patch_size": 2,
                "patch_size": 14,
                "spatial_merge_size": 2,
                "window_size": 28,
            }
    elif family in {"kimi25_text_dense", "kimi3_mla_dense"}:
        common.update(
            model_type="kimi_k25" if family == "kimi25_text_dense" else "kimi_k3",
            num_key_value_heads=4,
            q_lora_rank=64,
            kv_lora_rank=64,
            qk_nope_head_dim=32,
            qk_rope_head_dim=32,
            v_head_dim=32,
            n_routed_experts=0,
            n_shared_experts=0,
            first_k_dense_replace=2,
            moe_layer_freq=1,
        )
        if family == "kimi3_mla_dense":
            common.update(
                v_head_dim=64,
                num_experts_per_token=2,
                moe_renormalize=True,
                attn_res_block_size=2,
                mla_use_nope=True,
                linear_attn_config={
                    "head_dim": 64,
                    "num_heads": 4,
                    "short_conv_kernel_size": 4,
                    "kda_layers": [],
                },
            )
        return {
            "model_type": common["model_type"],
            "torch_dtype": "float16",
            "text_config": common,
            "vision_config": {
                "vt_hidden_size": 128,
                "qkv_hidden_size": 128,
                "patch_size": 14,
                "init_pos_emb_height": 2,
                "init_pos_emb_width": 2,
                "vt_num_attention_heads": 2,
                "vt_intermediate_size": 256,
                "vt_num_hidden_layers": 1,
                "merge_kernel_size": [2, 2],
                "mm_hidden_size": 128,
                "text_hidden_size": 256,
                "projector_ln_eps": 1e-6,
            },
        }
    elif family in QWEN35_FAMILIES:
        common.update(
            model_type="qwen3_5" if family == "qwen35_text" else "qwen3_5_moe",
            layer_types=["linear_attention", "full_attention"],
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=64,
            linear_value_head_dim=64,
            linear_conv_kernel_dim=4,
            position_id_axes=3,
            rope_parameters={
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0,
                "mrope_section": [8, 12, 12],
                "mrope_interleaved": True,
            },
        )
        if family == "qwen35_moe_text":
            common.update(
                num_experts=4,
                num_experts_per_tok=2,
                moe_intermediate_size=256,
                shared_expert_intermediate_size=256,
                norm_topk_prob=True,
            )
        return {
            "model_type": common["model_type"],
            "torch_dtype": "float16",
            "text_config": common,
        }
    return common


def execution_policy(family):
    if family not in FAMILIES:
        raise ValueError("Unsupported synthetic fixture family")
    return {
        "cache": "paged" if family in PAGED_FAMILIES else "static",
        "attention_backend": "flash-attn"
        if family == "qwen3_flash"
        else "paged-attn"
        if family in PAGED_FAMILIES
        else "default",
        "mamba_state_indices": family in RECURRENT_FAMILIES,
        "full_logits": family not in RECURRENT_FAMILIES,
        "cpu_weight_audit": "raw_checkpoint_bytes_and_public_load_metadata_before_gpu_finalize"
        if family in W4_FAMILIES
        else "original_loader_and_finalize",
        "tensor_parallel_size": 1,
        "graph": False,
        "media": "minicpmv_pixels_prefill"
        if family == "minicpmv_pixels"
        else "none_text_only",
        "kv_cache_dtype": "int8" if family == "qwen3_kv_i8" else None,
        **(
            {"use_mla": family == "deepseek_v2_mla"}
            if family in {"deepseek_v2_attention", "deepseek_v2_mla", "deepseek_v2_routed_shared"}
            else {}
        ),
    }


def media_specification(family):
    if family != "minicpmv_pixels":
        return None
    return {
        "file": "pixels.npy",
        "shape": [1, 3, 28, 28],
        "dtype": "float16",
        "image_bound": [[[1, 5]]],
        "tgt_sizes": [[2, 2]],
        "image_req_ids": [0],
        "prefill_only": True,
    }


def packed_nibbles(values):
    """Eight raw U4 values in one signed checkpoint I32, low nibble first."""
    if len(values) != 8 or any(type(v) is not int or not 0 <= v < 16 for v in values):
        raise ValueError("Exactly eight unsigned four-bit values are required")
    result = sum(value << (4 * index) for index, value in enumerate(values))
    return result - (1 << 32) if result >= (1 << 31) else result


def gpt2_checkpoint(native):
    """Invert the fixed original HF GPT2 remapper, including Conv1D transpose."""
    import numpy as np

    raw = dict(native)
    for prefix in sorted(
        name.removesuffix("q_proj.weight")
        for name in raw
        if name.endswith("attn.q_proj.weight")
    ):
        for suffix in ("weight", "bias"):
            keys = [
                prefix + projection + "." + suffix
                for projection in ("q_proj", "k_proj", "v_proj")
            ]
            if not all(key in raw for key in keys):
                raise ValueError("GPT2 native QKV schema is incomplete")
            fused = np.concatenate([raw.pop(key) for key in keys], axis=0)
            raw[prefix + "c_attn." + suffix] = fused.T if suffix == "weight" else fused
    result = {}
    for name, value in raw.items():
        target = name
        if name.endswith(
            ("attn.o_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")
        ):
            value = value.T
        target = target.replace(".attn.o_proj.weight", ".attn.c_proj.weight")
        target = target.replace(".attn.o_proj_bias", ".attn.c_proj.bias")
        target = target.replace(".mlp.c_proj_bias", ".mlp.c_proj.bias")
        for first, second in [
            ("model.embed_tokens.", "transformer.wte."),
            ("model.embed_positions.", "transformer.wpe."),
            ("model.norm.", "transformer.ln_f."),
            ("model.layers.", "transformer.h."),
        ]:
            if target.startswith(first):
                target = second + target[len(first) :]
                break
        if target in result:
            raise ValueError("GPT2 checkpoint inverse remap collision")
        result[target] = np.ascontiguousarray(value)
    return result


def baichuan2_head(shape, dtype):
    """Unnormalized two-coordinate rows with a known and exactly representable norm."""
    import numpy as np

    raw = np.zeros(shape, dtype=dtype)
    rows = np.arange(shape[0])
    first = rows % shape[1]
    second = (first + 17) % shape[1]
    raw[rows, first] = 3 / 64
    raw[rows, second] = np.where(rows % 2, -4 / 64, 4 / 64)
    normalized = (raw.astype(np.float32) / np.float32(5 / 64)).astype(dtype)
    return raw, normalized


def fused_checkpoint(native, family):
    """Inverse the fixed Baichuan/GLM/ChatGLM raw checkpoint transformations."""
    import numpy as np

    raw, changes = dict(native), []
    groups = []
    if family in BAICHUAN_FAMILIES | {"chatglm_fused"}:
        groups.append(
            (
                "self_attn.",
                ("q_proj", "k_proj", "v_proj"),
                "W_pack" if family in BAICHUAN_FAMILIES else "query_key_value",
            )
        )
    if family in {"glm4_fused", "chatglm_fused"}:
        groups.append(
            (
                "mlp.",
                ("gate_proj", "up_proj"),
                "gate_up_proj" if family == "glm4_fused" else "dense_h_to_4h",
            )
        )
    for parent, components, fused_name in groups:
        prefixes = sorted(
            key.removesuffix(components[0] + ".weight")
            for key in raw
            if key.endswith(parent + components[0] + ".weight")
        )
        if not prefixes:
            raise ValueError("Required fused checkpoint projection is absent")
        for prefix in prefixes:
            for suffix in ("weight", "bias"):
                keys = [prefix + component + "." + suffix for component in components]
                if not any(key in raw for key in keys):
                    continue
                if not all(key in raw for key in keys):
                    raise ValueError("Incomplete fused checkpoint projection")
                target = prefix + fused_name + "." + suffix
                raw[target] = np.ascontiguousarray(
                    np.concatenate([raw.pop(key) for key in keys], axis=0)
                )
                changes.append(
                    {
                        "raw": [target],
                        "native": keys,
                        "operation": "original " + family + " fused checkpoint split",
                    }
                )
    if family == "chatglm_fused":
        result = {}
        for key, value in raw.items():
            key = key.replace("model.layers.", "transformer.encoder.layers.")
            key = key.replace(
                "model.embed_tokens", "transformer.embedding.word_embeddings"
            )
            key = key.replace("model.norm", "transformer.encoder.final_layernorm")
            key = key.replace("lm_head", "transformer.output_layer")
            key = key.replace("self_attn.o_proj", "self_attn.dense")
            key = key.replace("self_attn.", "self_attention.")
            key = key.replace("mlp.down_proj", "mlp.dense_4h_to_h")
            if key in result:
                raise ValueError("ChatGLM inverse checkpoint key collision")
            result[key] = value
        raw = result
        changes.append(
            {"operation": "original ChatGLM transformer/encoder/module-name remap"}
        )
    return raw, changes


def is_derived(key):
    # Only the two explicitly supported MoE implementations; these backing
    # stores alias their numbered expert gate/up/down checkpoint views.
    return key.endswith(
        (".experts.w1", ".experts.w2", ".experts.w13_weight", ".experts.w2_weight")
    )


def offset_norm(key):
    return key in {
        "model.norm.weight",
        "model.language_model.norm.weight",
    } or key.endswith(
        (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
        )
    )


def grouped_ranges(row_counts, groups):
    if (
        not row_counts
        or type(groups) is not int
        or groups <= 0
        or any(
            type(rows) is not int or rows <= 0 or rows % groups for rows in row_counts
        )
    ):
        raise ValueError("Grouped checkpoint projection has invalid geometry")
    return [
        (source, group * (rows // groups), (group + 1) * (rows // groups))
        for group in range(groups)
        for source, rows in enumerate(row_counts)
    ]


def grouped_pack(arrays, groups):
    import numpy as np

    if any(a.ndim != 2 for a in arrays):
        raise ValueError("Grouped checkpoint projection has invalid geometry")
    pieces = grouped_ranges([a.shape[0] for a in arrays], groups)
    if len({a.shape[1] for a in arrays}) != 1:
        raise ValueError("Grouped projection input widths differ")
    return np.ascontiguousarray(
        np.concatenate(
            [arrays[source][start:stop] for source, start, stop in pieces], axis=0
        )
    )


def import_lm(wheel_root):
    sys.path.insert(0, str(wheel_root))
    from infinilm import _core as core
    from infinilm.cache.cache import StaticKVCacheConfig
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import InferEngine

    return core, StaticKVCacheConfig, DistConfig, InferEngine


def prepare(family, root, wheel_root):
    import numpy as np
    from safetensors.numpy import save_file

    root, wheel_root = Path(root), Path(wheel_root)
    root.mkdir(parents=True, exist_ok=False)
    target_fixture = None
    if family == "minicpm_eagle_target":
        prepare("minicpm4_mup", root / "target-model", wheel_root)
        target_fixture = {
            "directory": "target-model",
            "family": "minicpm4_mup",
            "lock_sha256": sha256_file(root / "target-model/fixture.lock.json"),
            "scope": "Public target forward_raw hidden_states conditions Eagle; not speculative scheduling or acceptance",
        }
    config = configuration(family)
    write_json_new(root / "config.json", config)
    core, Cache, Dist, Engine = import_lm(wheel_root)
    cpu_cache = Cache(max_batch_size=1, max_cache_len=256)
    cpu_backend = "default"
    if family == "kimi3_mla_dense":
        # K3 rejects static attention during construction on every device.
        # This CPU instance only obtains public weight layouts, never executes.
        from infinilm.cache.cache import PagedKVCacheConfig

        cpu_cache = PagedKVCacheConfig(num_blocks=8, block_size=256, max_batch_size=1)
        cpu_backend = "paged-attn"
    engine = Engine(
        str(root),
        device=core.device("cpu"),
        distributed_config=Dist(1),
        cache_config=cpu_cache,
        attention_backend=cpu_backend,
        enable_graph_compiling=False,
        weight_load_mode="sync",
        kv_cache_dtype=execution_policy(family)["kv_cache_dtype"],
        use_mla=execution_policy(family).get("use_mla", False),
    )
    parameters = engine.state_dict()
    if len(parameters) != 1:
        raise ValueError("Fixture schema inspection requires one complete CPU rank")
    types = {
        core.float16: "float16",
        core.float32: "float32",
        core.int32: "int32",
        core.int64: "int64",
        core.int8: "int8",
    }
    layouts, native, derived, transforms = {}, {}, {}, []
    for name, underlying in sorted(parameters[0].items()):
        tensor = core.Tensor(underlying)
        dtype = next(
            (tag for value, tag in types.items() if tensor.dtype == value), None
        )
        if dtype is None or dtype not in {"float16", "float32", "int8", "int32"}:
            raise ValueError("Unexpected fixture parameter dtype: " + name)
        shape, strides = list(tensor.shape), list(tensor.strides)
        layouts[name] = {"shape": shape, "strides": strides, "dtype": dtype}
        if is_derived(name):
            derived[name] = {
                "shape": shape,
                "dtype": dtype,
                "relation": "backing storage aliases numbered expert gate/up/down checkpoint views; never independently initialized",
            }
            continue
        seed = SEED ^ int.from_bytes(
            hashlib.sha256(name.encode()).digest()[:8], "little"
        )
        rng = np.random.Generator(np.random.PCG64(seed))
        if dtype == "int8":
            if family != "qwen3_i8" or not name.endswith(".weight"):
                raise ValueError("Unexpected INT8 raw parameter: " + name)
            value = rng.integers(-7, 8, size=shape, dtype=np.int8)
        elif dtype == "int32":
            if family not in W4_FAMILIES:
                raise ValueError("Unexpected packed INT32 parameter: " + name)
            if name.endswith(".qweight"):
                lanes = rng.integers(1, 16, size=(*shape, 8), dtype=np.uint32)
                shifts = np.arange(8, dtype=np.uint32) * 4
                value = np.bitwise_or.reduce(lanes << shifts, axis=-1).view(np.int32)
            elif name.endswith(".qzeros"):
                value = np.full(
                    shape,
                    packed_nibbles([8 if family == "qwen3_awq" else 7] * 8),
                    dtype=np.int32,
                )
            elif name.endswith(".g_idx") and len(shape) == 1:
                value = np.arange(shape[0], dtype=np.int32) // 128
            else:
                raise ValueError("Unknown packed checkpoint field: " + name)
        else:
            value = rng.uniform(-0.03125, 0.03125, size=shape).astype(dtype)
        if ("norm" in name or ".ln_" in name) and name.endswith("weight"):
            value.fill(
                0.0 if family in RECURRENT_FAMILIES and offset_norm(name) else 1.0
            )
        elif name.endswith("A_log"):
            if family == "mamba":
                value[:] = np.log(np.arange(1, shape[-1] + 1, dtype=np.float32))
            else:
                value.fill(0.0)
        elif name.endswith(".D"):
            value.fill(1.0)
        elif name.endswith(("dt_proj.bias", "dt_bias")):
            value.fill(-3.0)
        elif name.endswith(
            (".weight_scale", ".scales", ".kv_cache_k_scale", ".kv_cache_v_scale")
        ):
            value.fill(1.0 / 64)
        native[name] = np.ascontiguousarray(value)
    if not native or (family in {"moe", "gated_delta"} and not derived):
        raise ValueError("Missing required native/derived parameter evidence")
    if family == "videonsa_static":
        # Both public native keys bind the same Weight in VideoNSAPatchEmbed.
        # The original remapper publishes the 5D raw key to both aliases.
        native["visual.patch_embed.proj_weight"] = native[
            "visual.patch_embed.proj.weight"
        ]
    raw = dict(native)
    if family == "videonsa_static":
        raw.pop("visual.patch_embed.proj_weight")
        raw["visual.patch_embed.proj.weight"] = np.ascontiguousarray(
            raw["visual.patch_embed.proj.weight"].reshape(128, 3, 2, 14, 14)
        )
        transforms.append(
            {
                "raw": ["visual.patch_embed.proj.weight"],
                "native": [
                    "visual.patch_embed.proj.weight",
                    "visual.patch_embed.proj_weight",
                ],
                "operation": "original VideoNSA 5D patch flatten plus shared native Weight aliases",
            }
        )
    elif family in QWEN35_FAMILIES:
        prefixes = sorted(
            name.removesuffix("in_proj_q.weight")
            for name in raw
            if name.endswith("linear_attn.in_proj_q.weight")
        )
        if not prefixes:
            raise ValueError("Qwen3.5 fixture requires real linear attention")
        for prefix in prefixes:
            keys = [prefix + "in_proj_" + part + ".weight" for part in ("q", "k", "v")]
            raw[prefix + "in_proj_qkv.weight"] = np.ascontiguousarray(
                np.concatenate([raw.pop(key) for key in keys], axis=0)
            )
            transforms.append(
                {
                    "raw": [prefix + "in_proj_qkv.weight"],
                    "native": keys,
                    "operation": "original Qwen3.5 contiguous Q/K/V split",
                }
            )
        if family == "qwen35_moe_text":
            prefixes = sorted(
                name.removesuffix("0.gate_proj.weight")
                for name in raw
                if name.endswith(".mlp.experts.0.gate_proj.weight")
            )
            if not prefixes:
                raise ValueError("Qwen3.5 MoE fixture requires numbered real experts")
            count = config["text_config"]["num_experts"]
            for prefix in prefixes:
                gates = [
                    np.concatenate(
                        [
                            raw.pop(prefix + str(i) + ".gate_proj.weight"),
                            raw.pop(prefix + str(i) + ".up_proj.weight"),
                        ],
                        axis=0,
                    )
                    for i in range(count)
                ]
                down = [
                    raw.pop(prefix + str(i) + ".down_proj.weight") for i in range(count)
                ]
                raw[prefix + "gate_up_proj"] = np.ascontiguousarray(np.stack(gates))
                raw[prefix + "down_proj"] = np.ascontiguousarray(np.stack(down))
                transforms.append(
                    {
                        "raw": [prefix + "gate_up_proj", prefix + "down_proj"],
                        "operation": "original Qwen3.5-MoE packed 3D expert split",
                    }
                )
        transforms.append(
            {
                "raw": [name for name in raw if offset_norm(name)],
                "operation": "original Qwen3.5 offset norm +1 during load",
            }
        )
    elif family in BAICHUAN_FAMILIES | {"glm4_fused", "chatglm_fused"}:
        raw, transforms = fused_checkpoint(native, family)
        if family == "baichuan2_normalized_head":
            name = "lm_head.weight"
            weight = native[name]
            raw[name], native[name] = baichuan2_head(weight.shape, weight.dtype)
            transforms.append({
                "raw": [name], "native": [name],
                "operation": "original Baichuan2 checkpoint row L2 normalization",
                "raw_row_norm": 5 / 64,
            })
    elif family == "fm9g_mup":
        transforms.append(
            {
                "raw": ["model.embed_tokens.weight"],
                "operation": "original FM9G checkpoint embedding scale_emb multiplication",
                "factor": config["scale_emb"],
            }
        )
    elif family == "gpt2":
        raw = gpt2_checkpoint(native)
        transforms.append(
            {
                "operation": "original GPT2 HF fused QKV split, Conv1D transpose and module-name remap"
            }
        )
    elif family == "mamba":
        for name in list(raw):
            target = name.replace(
                ".mixer.conv1d_weight", ".mixer.conv1d.weight"
            ).replace(".mixer.conv1d_bias", ".mixer.conv1d.bias")
            if target != name:
                raw[target] = raw.pop(name)
                transforms.append(
                    {
                        "raw": [target],
                        "native": [name],
                        "operation": "original Mamba checkpoint name remap",
                    }
                )
    elif family == "gated_delta":
        prefixes = sorted(
            name.removesuffix("in_proj_q.weight")
            for name in raw
            if name.endswith("linear_attn.in_proj_q.weight")
        )
        if not prefixes:
            raise ValueError(
                "GatedDelta fixture did not instantiate linear-attention projections"
            )
        for prefix in prefixes:
            for suffixes, packed in (
                (
                    [
                        "in_proj_q.weight",
                        "in_proj_k.weight",
                        "in_proj_v.weight",
                        "in_proj_z.weight",
                    ],
                    "in_proj_qkvz.weight",
                ),
                (["in_proj_b.weight", "in_proj_a.weight"], "in_proj_ba.weight"),
            ):
                keys = [prefix + suffix for suffix in suffixes]
                raw[prefix + packed] = grouped_pack(
                    [raw.pop(key) for key in keys], config["linear_num_key_heads"]
                )
                transforms.append(
                    {
                        "raw": [prefix + packed],
                        "native": keys,
                        "operation": "original Qwen3Next grouped fused projection split",
                    }
                )
        transforms.append(
            {
                "raw": [name for name in raw if offset_norm(name)],
                "operation": "original Qwen3Next offset norm +1 during load",
            }
        )
    # numpy writer records actual floating-point/integer tensors. No Torch, empty stubs, or
    # uninitialized skip_load path participates in this checkpoint.
    save_file(
        raw,
        str(root / "model.safetensors"),
        metadata={"format": "pt", "fixture_seed": str(SEED)},
    )
    raw_records = {
        name: {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "sha256": hashlib.sha256(value.tobytes(order="C")).hexdigest(),
            "bytes": value.nbytes,
        }
        for name, value in sorted(raw.items())
    }
    native_expected = {
        name: {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "sha256": hashlib.sha256(value.tobytes(order="C")).hexdigest(),
        }
        for name, value in sorted(native.items())
    }
    # Offset norms are transformed by the original loader. Expected post-load
    # tensors use its resulting gamma, rather than the raw zero-centered value.
    if family in RECURRENT_FAMILIES:
        for name in native_expected:
            if offset_norm(name):
                expected = np.ascontiguousarray(
                    native[name] + np.array(1, dtype=native[name].dtype)
                )
                native_expected[name]["sha256"] = hashlib.sha256(
                    expected.tobytes()
                ).hexdigest()
    elif family == "fm9g_mup":
        name = "model.embed_tokens.weight"
        expected = np.ascontiguousarray(
            native[name] * np.array(config["scale_emb"], dtype=native[name].dtype)
        )
        native_expected[name]["sha256"] = hashlib.sha256(expected.tobytes()).hexdigest()
    media = media_specification(family)
    if media:
        pixels = (
            np.random.Generator(np.random.PCG64(SEED))
            .uniform(-1.0, 1.0, size=media["shape"])
            .astype(media["dtype"])
        )
        np.save(root / media["file"], pixels, allow_pickle=False)
        media["sha256"] = sha256_file(root / media["file"])
        media["raw_sha256"] = hashlib.sha256(pixels.tobytes()).hexdigest()
    schema = {
        "format_version": 1,
        "scope": "Synthetic mechanism checkpoint; not a pretrained model or quality acceptance",
        "family": family,
        "execution": execution_policy(family),
        "media_input": media,
        "seed": SEED,
        "numpy_version": np.__version__,
        "rng": "PCG64 per native key SHA256-derived seed",
        "native_layouts": layouts,
        "raw_weights": raw_records,
        "expected_native_weights": native_expected,
        "derived_weights": derived,
        "checkpoint_transforms": transforms,
        "inspected_wheel_root": str(wheel_root),
        "inspected_ops_sha256": sha256_file(
            wheel_root / "infinilm/_lib/libinfiniops.so"
        ),
        "generator_sha256": sha256_file(Path(__file__).resolve()),
    }
    if target_fixture is not None:
        schema["target_fixture"] = target_fixture
    write_json_new(root / "fixture-schema.json", schema)
    files = tree_manifest(root)
    write_json_new(
        root / "fixture.lock.json",
        {"files": files, "manifest_sha256": manifest_digest(files)},
    )
    return {
        "status": "CHECKPOINT_PREPARED_NOT_EXECUTED",
        "family": family,
        "raw_weight_count": len(raw),
        "derived_count": len(derived),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wheel-root", type=Path, required=True)
    args = parser.parse_args()
    if hasattr(os, "sched_getaffinity"):
        available = sorted(os.sched_getaffinity(0) - {0})
        if not available:
            raise ValueError("No non-performance CPU available")
        os.sched_setaffinity(0, {available[0]})
    print(json.dumps(prepare(args.family, args.output, args.wheel_root)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
