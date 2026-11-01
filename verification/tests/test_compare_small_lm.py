import copy
import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location(
    "compare_small_lm",
    Path(__file__).resolve().parents[1] / "tools/compare_small_lm.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class CompareSmallTests(unittest.TestCase):
    def test_eagle_cannot_claim_conditioning_without_real_unique_target_outputs(self):
        a, b = self.records("minicpm_eagle_target")
        for record in (a, b):
            record["execution"] = MODULE.execution_policy(record["family"])
            record["cpu_weight_audit"] = record["execution"]["cpu_weight_audit"]
        with self.assertRaisesRegex(ValueError, "target"):
            MODULE.validate_records(a, b)
        for record in (a, b):
            record["target_model"] = {
                "family": "minicpm4_mup", "fixture_before": "same", "fixture_after": "same",
                "cpu_post_load_native_weights_verified": {"weight": "digest"},
                "gpu_original_loader_and_finalizer_completed": True,
                "cache_reset_hidden_states_bitwise_equal": True,
            }
            for session in record["sessions"]:
                for step in session["steps"]:
                    step["target_hidden_states"] = {
                        "file": f"session-{session['session']}-target-hidden-{step['index']:03d}.npy",
                        "sha256": "digest", "shape": [1, 6 if step["index"] == 0 else 1, 256],
                        "dtype": "float16", "nonzero": True,
                        "source": "Unmodified MiniCPM4 public forward_raw output hidden_states",
                    }
        MODULE.validate_records(a, b)
        b["sessions"][1]["steps"][1]["target_hidden_states"]["file"] = "session-0-target-hidden-000.npy"
        with self.assertRaisesRegex(ValueError, "target hidden"):
            MODULE.validate_records(a, b)

    def test_qwen35_token_only_results_cannot_claim_full_logits(self):
        for family in ("qwen35_text", "qwen35_moe_text"):
            a, b = self.records("gated_delta")
            for record in (a, b):
                record["family"] = family
                record["execution"] = MODULE.execution_policy(family)
                record["cpu_weight_audit"] = record["execution"]["cpu_weight_audit"]
            MODULE.validate_records(a, b)
            b["cache_reset_logits_bitwise_equal"] = True
            with self.assertRaisesRegex(ValueError, "fabricated"):
                MODULE.validate_records(a, b)

    def test_reusing_one_real_logits_file_cannot_count_as_multiple_steps(self):
        a, b = self.records()
        for record in (a, b):
            record["sessions"][0]["steps"][1]["logits_file"] = (
                "session-0-logits-000.npy"
            )
        with self.assertRaisesRegex(ValueError, "logits"):
            MODULE.validate_records(a, b)
        a, b = self.records()
        b["sessions"][1]["steps"][0]["logits_file"] = "session-0-logits-000.npy"
        with self.assertRaisesRegex(ValueError, "logits"):
            MODULE.validate_records(a, b)

    def test_extended_quantized_record_requires_distinct_raw_audit_boundary(self):
        a, b = self.records("qwen3_awq")
        with self.assertRaisesRegex(ValueError, "policy"):
            MODULE.validate_records(a, b)
        for record in (a, b):
            record["execution"] = MODULE.execution_policy("qwen3_awq")
            record["cpu_weight_audit"] = record["execution"]["cpu_weight_audit"]
            record["cpu_post_load_native_weights_verified"] = None
            record["raw_checkpoint_weights_verified"] = {"weight": "digest"}
            record["cpu_loaded_parameter_metadata_verified"] = {
                "weight": {"shape": [1]}
            }
            record["cpu_post_load_byte_audit_limitation"] = "Not verified"
        MODULE.validate_records(a, b)
        b["cpu_post_load_native_weights_verified"] = {"weight": "fabricated"}
        with self.assertRaisesRegex(ValueError, "fabricated"):
            MODULE.validate_records(a, b)
        b["cpu_post_load_native_weights_verified"] = None
        b["cpu_weight_audit"] = "original_loader_and_finalize"
        with self.assertRaisesRegex(ValueError, "policy"):
            MODULE.validate_records(a, b)

    def records(self, family="moe"):
        record = {
            "label": "baseline",
            "status": "SYNTHETIC_MECHANISM_BASELINE_RECORDED",
            "errors": [],
            "family": family,
            "fixture_before": "same",
            "fixture_after": "same",
            "wheel_tree_before": "tree",
            "wheel_tree_after": "tree",
            "gpu_original_loader_and_finalizer_completed": True,
            "cache_reset_token_ids_equal": True,
            "cache_reset_logits_bitwise_equal": None
            if family == "gated_delta"
            else True,
            "cpu_post_load_native_weights_verified": {"weight": "digest"},
            "cache": "same",
            "runner_sha256": "same",
            "native_key_audit": "same",
            "derived_weights": {},
            "output_evidence": "same",
            "sessions": [],
        }
        for session in range(2):
            record["sessions"].append(
                {
                    "session": session,
                    "prompt_token_ids": [1, 7, 13, 23, 42, 17],
                    "generated_token_ids": list(range(8)),
                    "steps": [
                        {
                            "index": i,
                            "token_id": i,
                            "logits_file": None
                            if family == "gated_delta"
                            else f"session-{session}-logits-{i:03d}.npy",
                            "logits_sha256": None
                            if family == "gated_delta"
                            else "digest",
                            "execution_report": None,
                        }
                        for i in range(8)
                    ],
                }
            )
        candidate = copy.deepcopy(record)
        candidate.update(
            label="candidate", status="SYNTHETIC_MECHANISM_CANDIDATE_RECORDED"
        )
        return record, candidate

    def test_incomplete_execution_and_truncated_steps_fail(self):
        a, b = self.records()
        MODULE.validate_records(a, b)
        b["sessions"][0]["steps"].pop()
        with self.assertRaisesRegex(ValueError, "Missing"):
            MODULE.validate_records(a, b)
        a, b = self.records()
        b["status"] = "FAILED"
        with self.assertRaisesRegex(ValueError, "complete"):
            MODULE.validate_records(a, b)

    def test_null_gated_logits_are_not_bitwise_qualification(self):
        a, b = self.records("gated_delta")
        MODULE.validate_records(a, b)
        b["cache_reset_logits_bitwise_equal"] = True
        with self.assertRaisesRegex(ValueError, "fabricated"):
            MODULE.validate_records(a, b)

    def test_changed_runner_weights_and_inputs_are_rejected(self):
        for field in [
            "runner_sha256",
            "cpu_post_load_native_weights_verified",
            "cache",
            "native_key_audit",
        ]:
            a, b = self.records()
            b[field] = {"changed": "input"}
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, "differ"),
            ):
                MODULE.validate_records(a, b)
        a, b = self.records()
        b["fixture_after"] = "changed"
        with self.assertRaisesRegex(ValueError, "immutability"):
            MODULE.validate_records(a, b)

    def test_missing_logits_and_inconsistent_tokens_fail(self):
        a, b = self.records()
        b["sessions"][1]["steps"][2]["logits_file"] = None
        with self.assertRaisesRegex(ValueError, "logits"):
            MODULE.validate_records(a, b)
        a, b = self.records()
        b["sessions"][0]["steps"][2]["token_id"] = 20
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            MODULE.validate_records(a, b)


if __name__ == "__main__":
    unittest.main()
