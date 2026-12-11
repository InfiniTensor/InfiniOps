import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location(
    "small_lm_fixtures",
    Path(__file__).resolve().parents[1] / "tools/small_lm_fixtures.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class SmallFixtureTests(unittest.TestCase):
    def test_remaining_factories_do_not_alias_llama_or_claim_visual_execution(self):
        for family, kind in [
            ("ernie_text_dense", "ernie4_5_moe_vl"),
            ("kimi25_text_dense", "kimi_k25"),
            ("kimi3_mla_dense", "kimi_k3"),
            ("videonsa_static", "videonsa"),
            ("minicpm_eagle_target", "minicpm_eagle"),
        ]:
            self.assertEqual(MODULE.configuration(family)["model_type"], kind)
            self.assertEqual(MODULE.execution_policy(family)["media"], "none_text_only")
        ernie = MODULE.configuration("ernie_text_dense")
        self.assertEqual(ernie["rope_scaling"]["mrope_section"], [8, 8, 16])
        self.assertFalse(ernie["use_moe"])
        self.assertEqual(MODULE.execution_policy("kimi3_mla_dense")["cache"], "paged")
        self.assertFalse(MODULE.execution_policy("kimi3_mla_dense")["mamba_state_indices"])
        self.assertEqual(MODULE.configuration("kimi3_mla_dense")["text_config"]["linear_attn_config"]["kda_layers"], [])
        self.assertEqual(MODULE.configuration("videonsa_static")["vision_config"]["depth"], 1)

    def test_qwen35_uses_own_nested_config_and_recurrent_text_boundary(self):
        for family, kind in [
            ("qwen35_text", "qwen3_5"),
            ("qwen35_moe_text", "qwen3_5_moe"),
        ]:
            config = MODULE.configuration(family)
            self.assertEqual(config["model_type"], kind)
            self.assertEqual(
                config["text_config"]["layer_types"],
                ["linear_attention", "full_attention"],
            )
            self.assertEqual(
                sum(config["text_config"]["rope_parameters"]["mrope_section"]), 32
            )
            self.assertFalse(MODULE.execution_policy(family)["full_logits"])
            self.assertTrue(MODULE.execution_policy(family)["mamba_state_indices"])
            self.assertEqual(MODULE.execution_policy(family)["media"], "none_text_only")
        self.assertTrue(MODULE.offset_norm("model.language_model.norm.weight"))

    def test_mla_fp32_and_router_branches_are_explicit(self):
        self.assertEqual(MODULE.configuration("qwen3_fp32")["torch_dtype"], "float32")
        self.assertFalse(MODULE.execution_policy("deepseek_v2_attention")["use_mla"])
        self.assertTrue(MODULE.execution_policy("deepseek_v2_mla")["use_mla"])
        config = MODULE.configuration("deepseek_v2_attention")
        self.assertLess(
            config["v_head_dim"],
            config["qk_nope_head_dim"] + config["qk_rope_head_dim"],
        )
        self.assertEqual(
            MODULE.configuration("moe_sigmoid")["moe_router_backend"], "sigmoid"
        )
        self.assertEqual(
            MODULE.configuration("moe_fused_gate")["moe_router_backend"], "fused_gate"
        )
        self.assertEqual(MODULE.configuration("moe_fused_gate")["num_experts"], 4)

    def test_deepseek_v2_selects_dense_then_routed_and_shared_experts(self):
        family = "deepseek_v2_routed_shared"
        config = MODULE.configuration(family)
        self.assertEqual(config["model_type"], "deepseek_v2")
        self.assertEqual(config["torch_dtype"], "float16")
        self.assertEqual(
            (config["first_k_dense_replace"], config["num_hidden_layers"]), (1, 2)
        )
        self.assertEqual(
            (config["n_routed_experts"], config["num_experts_per_tok"],
             config["n_shared_experts"]), (4, 2, 1)
        )
        self.assertEqual((config["scoring_func"], config["topk_method"]), ("softmax", "greedy"))
        self.assertFalse(MODULE.execution_policy(family)["use_mla"])
        self.assertTrue(MODULE.execution_policy(family)["full_logits"])

    def test_distinct_factories_mup_and_legacy_config_fields_are_exercised(self):
        for family, kind in [
            ("llama", "llama"),
            ("qwen2_bias", "qwen2"),
            ("internlm3", "internlm3"),
            ("fm9g_mup", "fm9g"),
            ("minicpm4_mup", "minicpm4"),
            ("baichuan_fused", "baichuan"),
            ("glm4_fused", "glm4"),
            ("chatglm_fused", "chatglm"),
            ("deepseek_dense", "deepseek"),
        ]:
            self.assertEqual(MODULE.configuration(family)["model_type"], kind)
        chat = MODULE.configuration("chatglm_fused")
        self.assertNotIn("num_hidden_layers", chat)
        self.assertEqual(chat["num_layers"], 2)
        self.assertEqual(chat["partial_rotary_factor"], 0.5)
        self.assertTrue(MODULE.configuration("qwen2_bias")["attention_bias"])
        self.assertEqual(
            MODULE.configuration("baichuan_fused")["num_key_value_heads"], 4
        )
        self.assertNotEqual(MODULE.configuration("fm9g_mup")["scale_emb"], 1.0)
        self.assertNotEqual(MODULE.configuration("minicpm4_mup")["scale_depth"], 1.0)
        self.assertIsNone(MODULE.configuration("deepseek_dense")["n_routed_experts"])

    def test_baichuan2_preserves_the_original_loader_discriminator(self):
        first = MODULE.configuration("baichuan_fused")
        second = MODULE.configuration("baichuan2_normalized_head")
        self.assertEqual(first["model_type"], second["model_type"])
        self.assertNotEqual(first["vocab_size"], 125696)
        self.assertEqual(second["vocab_size"], 125696)
        self.assertEqual(second["hidden_size"], second["num_attention_heads"] * second["head_dim"])
        self.assertFalse(second["tie_word_embeddings"])
        self.assertTrue(MODULE.execution_policy("baichuan2_normalized_head")["full_logits"])

    def test_extended_configs_select_distinct_real_production_paths(self):
        self.assertEqual(MODULE.configuration("mistral_window")["sliding_window"], 4)
        self.assertEqual(MODULE.configuration("gpt2")["num_key_value_heads"], 4)
        i8 = MODULE.configuration("qwen3_i8")["quantization_config"]
        self.assertEqual(i8["format"], "int-quantized")
        self.assertTrue(i8["config_groups"]["group_0"]["input_activations"]["dynamic"])
        for family in MODULE.W4_FAMILIES:
            self.assertEqual(
                MODULE.configuration(family)["quantization_config"]["group_size"], 128
            )
            self.assertEqual(
                MODULE.execution_policy(family)["cpu_weight_audit"],
                "raw_checkpoint_bytes_and_public_load_metadata_before_gpu_finalize",
            )
        self.assertEqual(
            MODULE.execution_policy("qwen3_flash")["attention_backend"], "flash-attn"
        )
        self.assertEqual(
            MODULE.execution_policy("qwen3_kv_i8")["kv_cache_dtype"], "int8"
        )
        self.assertEqual(
            MODULE.execution_policy("qwen3_vl_text")["media"], "none_text_only"
        )
        self.assertEqual(
            MODULE.configuration("minicpmv_pixels")["vision_config"][
                "num_hidden_layers"
            ],
            1,
        )
        self.assertEqual(
            MODULE.media_specification("minicpmv_pixels")["image_bound"], [[[1, 5]]]
        )

    def test_visual_activation_is_accepted_by_fixed_siglip_implementation(self):
        self.assertEqual(
            MODULE.configuration("minicpmv_pixels")["vision_config"]["hidden_act"],
            "gelu_tanh",
        )

    def test_packed_int32_preserves_unsigned_nibbles_and_signed_storage(self):
        self.assertEqual(MODULE.packed_nibbles(list(range(8))), 0x76543210)
        self.assertEqual(MODULE.packed_nibbles([15] * 8), -1)
        self.assertEqual(MODULE.packed_nibbles([0] * 7 + [8]), -(1 << 31))
        for values in ([0] * 7, [0] * 7 + [16], [0] * 7 + [-1], [0] * 7 + [True]):
            with self.assertRaises(ValueError):
                MODULE.packed_nibbles(values)

    def test_grouped_projection_preserves_head_order_and_different_row_widths(self):
        arrays = [[1, 2], [3, 4], [5, 6, 7, 8]]
        rows = MODULE.grouped_ranges([2, 2, 4], 2)
        packed = [
            value
            for source, start, stop in rows
            for value in arrays[source][start:stop]
        ]
        self.assertEqual(packed, [1, 3, 5, 6, 2, 4, 7, 8])

    def test_grouped_projection_rejects_incompatible_geometry(self):
        for values, groups in [
            ([], 2),
            ([3, 2], 2),
            ([0, 2], 2),
            ([2, 2], 0),
            ([2, 2], True),
        ]:
            with self.subTest(groups=groups, row_counts=values):
                with self.assertRaises(ValueError):
                    MODULE.grouped_ranges(values, groups)

    def test_only_backing_stores_are_excluded_from_checkpoint(self):
        self.assertTrue(MODULE.is_derived("model.layers.0.mlp.experts.w13_weight"))
        self.assertTrue(MODULE.is_derived("model.layers.0.mlp.experts.w2"))
        self.assertFalse(
            MODULE.is_derived("model.layers.0.mlp.experts.0.down_proj.weight")
        )
        self.assertFalse(MODULE.is_derived("model.layers.0.mlp.gate.weight"))

    def test_offset_gamma_does_not_apply_to_gated_delta_norm(self):
        self.assertTrue(MODULE.offset_norm("model.norm.weight"))
        self.assertTrue(MODULE.offset_norm("model.layers.1.self_attn.q_norm.weight"))
        self.assertFalse(MODULE.offset_norm("model.layers.0.linear_attn.norm.weight"))

    def test_fixture_configs_include_real_mechanisms(self):
        moe = MODULE.configuration("moe")
        self.assertGreater(moe["num_experts"], moe["num_experts_per_tok"])
        delta = MODULE.configuration("gated_delta")
        self.assertEqual(delta["layer_types"], ["linear_attention", "full_attention"])
        self.assertEqual(delta["linear_key_head_dim"], 64)
        self.assertGreater(
            delta["linear_num_value_heads"], delta["linear_num_key_heads"]
        )
        self.assertEqual(MODULE.configuration("mamba")["torch_dtype"], "float32")
        with self.assertRaises(ValueError):
            MODULE.configuration("qwen3_vl")


if __name__ == "__main__":
    unittest.main()
