import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from probe_metax_published_paged import paged_metadata, physical_pages


class MetaXPagedMetadataTests(unittest.TestCase):
    def test_prefill_boundary_and_decode_use_distinct_physical_pages(self):
        class Core:
            int32 = "int32"
            int64 = "int64"

            @staticmethod
            def from_list(values, dtype):
                return values, dtype

        self.assertEqual(physical_pages(255, 16), (1, 3))
        self.assertEqual(physical_pages(257, 16), (1, 3))
        for prefill, decode, last_prefill_slot, first_decode_slot in (
            (2048, 128, 4095, 4352),
            (8192, 16, 16383, 16640),
        ):
            with self.subTest(prefill=prefill):
                pages = physical_pages(prefill, decode)
                self.assertEqual(len(pages), prefill // 256 + 1)
                metadata, slots = paged_metadata(Core, prefill - 1, 2, pages)
                self.assertEqual(slots, [last_prefill_slot, first_decode_slot])
                self.assertEqual(metadata["block_tables"], ([list(pages)], Core.int32))
                self.assertEqual(metadata["position_ids"], ([[prefill - 1, prefill]], Core.int64))
                self.assertEqual(metadata["total_kv_lengths"], ([prefill + 1], Core.int32))
