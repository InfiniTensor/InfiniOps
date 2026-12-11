"""Verify the EP audit detects missing keys and incorrectly replicated experts."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


tool = Path(__file__).resolve().parents[1] / "tools" / "validate_lm_moe_ep.py"
spec = importlib.util.spec_from_file_location("moe_ep_test_subject", tool)
ep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ep)


def keys(ids, layers=2):
    return {f"model.layers.{layer}.mlp.experts.{expert}.gate_proj.weight"
            for layer in range(layers) for expert in ids}


class ExpertRankVerificationTests(unittest.TestCase):
    def test_requires_contiguous_disjoint_experts_in_every_layer(self):
        self.assertEqual(ep.expert_placement([keys([0, 1, 2]), keys([3, 4])], 2, 5, "local_allreduce"), [
            {"rank": 0, "global_experts": [0, 1, 2], "moe_layers": 2},
            {"rank": 1, "global_experts": [3, 4], "moe_layers": 2},
        ])
        with self.assertRaisesRegex(RuntimeError, "Wrong experts on rank 1"):
            ep.expert_placement([keys([0, 1]), keys([2, 3], layers=1)], 2, 4, "local_allreduce")

    def test_replicated_tp_layout_cannot_pass_as_ep(self):
        replicated = [keys(range(4)), keys(range(4))]
        self.assertEqual(len(ep.expert_placement(replicated, 2, 4, "disabled")), 2)
        with self.assertRaisesRegex(RuntimeError, "Wrong experts on rank 0"):
            ep.expert_placement(replicated, 2, 4, "allgather_reducescatter")

    def test_only_fixed_qwen3_moe_can_expect_tp_weight_shape_rejection(self):
        config = {"model_type": "qwen3_moe", "num_experts": 128,
                  "moe_intermediate_size": 768, "hidden_size": 2048}
        self.assertEqual(
            ep.qwen3_moe_ep_weight_mismatch(config, 2),
            "MoE fused dense core packed weight shape mismatch for w13: "
            "expected [64, 1536, 2048], got [128, 768, 2048]",
        )
        with self.assertRaisesRegex(RuntimeError, "Invalid Qwen3-MoE EP rejection case"):
            ep.qwen3_moe_ep_weight_mismatch({**config, "model_type": "qwen3_next"}, 2)

    def test_graph_rejection_requires_exact_error_in_installed_weight_finalizer(self):
        site = Path("fixed-sdk-site").resolve()
        fn = site / "infinilm" / "infer_engine.py"
        message = "MoE fused dense core packed weight shape mismatch for w13"
        world = {}
        exec(compile(
            "def process_weights_after_loading(message):\n    raise RuntimeError(message)\n"
            "def reading_weights(message):\n    raise RuntimeError(message)\n",
            str(fn), "exec"), world)
        for name in ("process_weights_after_loading", "reading_weights"):
            with self.subTest(frame=name):
                try:
                    world[name](message)
                except RuntimeError as error:
                    self.assertEqual(ep.is_graph_weight_rejection(error, message, site),
                                     name == "process_weights_after_loading")
                    self.assertFalse(ep.is_graph_weight_rejection(error, message + " different", site))
                    self.assertFalse(ep.is_graph_weight_rejection(error, message, site.parent))

    def test_graph_weight_rejection_does_not_reenter_failed_engine_to_read_placement(self):
        site = Path("fixed-sdk-site").resolve()
        config = {"model_type": "qwen3_moe", "num_experts": 4,
                  "moe_intermediate_size": 256, "hidden_size": 256}
        message = ep.qwen3_moe_ep_weight_mismatch(config, 2)
        namespace = {}
        exec(compile("def process_weights_after_loading(message):\n    raise RuntimeError(message)\n",
                     str(site / "infinilm" / "infer_engine.py"), "exec"), namespace)
        engine = SimpleNamespace(dtype="bf16", state_dict=Mock(side_effect=RuntimeError(message)))
        ops = {"sha256": "fixed-ops"}
        benchmark = Mock()
        benchmark.sha256_file.return_value = "lock"
        benchmark.loaded_identity.return_value = {"project": {"infinilm/_lib/libinfiniops.so": ops}}
        fixture = {"path": "model", "lock": "fixture.lock.json", "lock_sha256": "lock", "manifest_sha256": "model"}
        runtime = {"nccl_library": "fixed-nccl", "nccl_sha256": "fixed-hash", "visible_devices": "4,5"}
        job = {"fixture": fixture, "manifest": {"root": str(site), "native_files": {}},
               "runtime": runtime, "tp": 2, "backend": "local_allreduce", "graph": True,
               "expect_qwen3_moe_ep_weight_rejection": True, "python": "fixed-python",
               "gpu_identity": "fixed-gpus"}
        modules = {
            "infinilm": SimpleNamespace(_core=SimpleNamespace(device=Mock(), set_device=Mock())),
            "infinilm.cache.cache": SimpleNamespace(PagedKVCacheConfig=Mock(), StaticKVCacheConfig=Mock()),
            "infinilm.distributed": SimpleNamespace(DistConfig=Mock()),
            "infinilm.infer_engine": SimpleNamespace(InferEngine=Mock(return_value=engine)),
            "infinilm.modeling_utils": SimpleNamespace(load_model_state_dict_by_file=Mock(
                side_effect=lambda *args, **kwargs: namespace["process_weights_after_loading"](message))),
        }
        with (patch.dict(sys.modules, modules), patch.object(sys, "path", sys.path.copy()),
              patch.object(ep, "read", return_value=config),
              patch.object(ep, "model_identity", return_value="model"),
              patch.object(ep, "verify_nccl_mapping"), patch.object(Path, "read_text", return_value="status"),
              patch.object(ep.os, "readlink", return_value="pid-namespace")):
            report = ep.execute(job, benchmark)
        self.assertEqual(report["status"], "QWEN3_MOE_EP_WEIGHT_SHAPE_REJECTED")
        self.assertEqual(report["stage"], "graph_weight_finalization")
        self.assertEqual(report["message"], message)
        self.assertIsNone(report["tp_weight_placement"])
        self.assertEqual(report["ops"], ops)
        engine.state_dict.assert_not_called()
        benchmark.observe_devices.assert_called_once_with(
            "4,5", "fixed-gpus", ep.os.getpid(), "expert_graph_weight_finalization_rejected", [])

    def test_bf16_readback_preserves_bits_and_samples_prefill_offsets(self):
        import numpy as np

        bits = np.array([0x3F80, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0], dtype=np.uint16).reshape(1, 3, 2)
        bf16 = object()
        tensor = SimpleNamespace(dtype=bf16, shape=bits.shape, data_ptr=lambda: bits.ctypes.data)
        tensor.to = lambda device: tensor
        tensor.contiguous = lambda: tensor
        values, raw = ep.read_logits(tensor, SimpleNamespace(bfloat16=bf16, device=lambda value: value))
        self.assertEqual(raw.tobytes(), bits.tobytes())
        self.assertEqual(ep.sampled_rows(values, [0, 1, 3], 2, 2).tolist(), [[1.0, 2.0], [5.0, 6.0]])
        with self.assertRaisesRegex(RuntimeError, "sampling offsets differ"):
            ep.sampled_rows(values, [0, 2, 4], 2, 2)

    def test_recurrent_ep_uses_distinct_pages_and_state_rows_across_decode(self):
        engine = SimpleNamespace(position_id_axes=1, reset_cache=Mock())
        core = SimpleNamespace(int32="int32", int64="int64",
                               from_list=lambda values, dtype: SimpleNamespace(_underlying=values))
        native = SimpleNamespace(Input=lambda ids, **kwargs: (ids, kwargs))
        outputs = iter(([5, 6, 7], [8, 9, 10]))

        def record(_core, _native, _engine, inputs, offsets, _vocab):
            tokens = next(outputs)
            return {"tokens": tokens, "sha256": str(tokens), "shape": [3, 32],
                    "dtype": "bfloat16", "execution": {"mode": "eager"}}

        with patch("validate_lm_packed_states.record", side_effect=record) as observed:
            results, = ep.run_recurrent_requests(engine, lambda batch: batch, core, native,
                                                {"vocab_size": 32}, False, workloads=((17, 3, 1),))
        engine.reset_cache.assert_called_once_with(3)
        first, second = (call.args[3][1] for call in observed.call_args_list)
        self.assertEqual(first["mamba_init_state_indices"], [0, 0, 0])
        self.assertEqual(first["mamba_final_state_indices"], [1, 2, 3])
        self.assertEqual(first["block_tables"], [[0], [1], [2]])
        self.assertEqual(second["past_sequence_lengths"], [17, 17, 17])
        self.assertEqual(second["mamba_init_state_indices"], [1, 2, 3])
        self.assertEqual(second["slot_mapping"], [17, 273, 529])
        self.assertEqual(observed.call_args_list[1].args[3][0], [[5, 6, 7]])
        self.assertEqual(results["steps"][1]["tokens"], [8, 9, 10])
