import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import metax_device
from validate_lm_packed_states import BLOCK_SIZE, compare_affected_rows, packed_layout, packed_tensor_parallel_size


class PackedStateInputs(unittest.TestCase):
    def test_metax_worker_placement_rejects_an_unadmitted_rank(self):
        for devices in ([7], [0], [0, 7], []):
            with self.subTest(devices=devices):
                rows = "".join(f"|   {device}      42   python     |\n" for device in devices)
                report = "| Process: |\n| 0      99  unrelated |\n" + rows
                with patch.object(metax_device.os, "getpid", return_value=42), patch.object(
                    metax_device.subprocess, "run", return_value=SimpleNamespace(stdout=report)
                ):
                    if devices == [7]:
                        self.assertEqual(metax_device.verify_worker_placement(7),
                                         {"pid": 42, "visible_ordinal": 7})
                    else:
                        with self.assertRaisesRegex(ValueError, "expected only 7"):
                            metax_device.verify_worker_placement(7)

    def test_packed_parallel_ranks_follow_device_admission(self):
        self.assertEqual(packed_tensor_parallel_size({"preflight": True}), 1)
        job = {"preflight": False, "tensor_parallel_size": 8,
               "runtime": {"visible_devices": "0,1,2,3,4,5,6,7"}}
        self.assertEqual(packed_tensor_parallel_size(job), 8)
        for devices in ("0,1,2,3", "0,1,2,3,4,5,6,6", "0,1,2,3,4,5,6,GPU-7"):
            with self.subTest(devices=devices), self.assertRaisesRegex(RuntimeError, "GPU ordinals"):
                packed_tensor_parallel_size({**job, "runtime": {"visible_devices": devices}})
        with self.assertRaisesRegex(RuntimeError, "single rank"):
            packed_tensor_parallel_size({**job, "preflight": True})

    def test_unequal_lengths_and_noncontiguous_page_boundary(self):
        layout = packed_layout([255, 3], [2, 1], [(17, 4), (29, 8)])
        self.assertEqual(layout["input_offsets"], [0, 2, 3])
        self.assertEqual(layout["cu_seqlens"], [0, 257, 261])
        self.assertEqual(layout["position_ids"], [255, 256, 3])
        self.assertEqual(layout["slot_mapping"], [18 * BLOCK_SIZE - 1, 4 * BLOCK_SIZE, 29 * BLOCK_SIZE + 3])
        with self.assertRaisesRegex(RuntimeError, "page extent"):
            packed_layout([255], [2], [(17,)])

    def test_owner_isolation_requires_effect_and_no_cross_request_change(self):
        original = {"last_row_sha256": ["a", "b", "c"]}
        compare_affected_rows(original, {"last_row_sha256": ["a", "new", "c"]}, {1})
        with self.assertRaisesRegex(RuntimeError, "exactly its owner"):
            compare_affected_rows(original, original, {1})
        with self.assertRaisesRegex(RuntimeError, "exactly its owner"):
            compare_affected_rows(original, {"last_row_sha256": ["mixed", "new", "c"]}, {1})
