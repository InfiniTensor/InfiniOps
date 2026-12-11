"""Check attribution of the fixed PP2 fail-stop behavior."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

tool = Path(__file__).resolve().parents[1] / "tools/validate_lm_rank_failure.py"
spec = importlib.util.spec_from_file_location("rank_failure_test_subject", tool)
rank = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rank)


class RankFailureTest(unittest.TestCase):
    def test_ccl_fail_stop_requires_live_unfinished_request_and_exact_failure_evidence(self):
        ops = {"path": "/sdk/libinfiniops.so", "sha256": "fixed"}
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            rank.write(folder / "coordinator-startup.json", {"pid": 101, "ops": ops})
            rank.write(folder / "coordinator-request.json", {
                "pid": 101, "request_id": "rank-exit-during-forward", "initial_output_tokens": [],
            })
            log = folder / "coordinator.log"
            log.write_text(
                "[InfiniCCL ERROR] nccl/api.h:31 - remote process exited or there was a network error",
                encoding="utf-8",
            )
            result = rank.collect_cuda_coordinator(folder, 86, 101, ops, True)
            self.assertEqual(result["error"], "ProcessExit")
            self.assertEqual(result["partial_tokens"], [])
            with self.assertRaisesRegex(RuntimeError, "Unexpected CUDA coordinator exit"):
                rank.collect_cuda_coordinator(folder, 86, 101, ops, False)
            with self.assertRaisesRegex(RuntimeError, "selected wheel"):
                rank.collect_cuda_coordinator(folder, 86, 102, ops, True)
            log.write_text("unrelated process termination", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Unexpected CUDA coordinator exit"):
                rank.collect_cuda_coordinator(folder, 86, 101, ops, True)
