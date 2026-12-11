import importlib.util
from pathlib import Path
import unittest


SPEC = importlib.util.spec_from_file_location(
    "validate_lm_qwen35_vision",
    Path(__file__).resolve().parents[1] / "tools/validate_lm_qwen35_vision.py",
)
VISION = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VISION)


class Qwen35VisionCacheReleaseTests(unittest.TestCase):
    def setUp(self):
        self.empty = {
            "num_blocks": 32,
            "block_size": 256,
            "num_free_blocks": 32,
            "usable_blocks": 32,
            "num_used_blocks": 0,
            "num_mamba_cache_blocks": 8,
            "num_free_mamba_cache_blocks": 7,
            "num_used_mamba_cache_blocks": 0,
        }
        self.retired = dict(self.empty, num_free_blocks=29, num_used_blocks=3)

    def test_accepts_eviction_ready_kv_pages(self):
        self.assertTrue(VISION.cache_capacity_restored(self.empty, self.retired))

    def test_rejects_live_kv_or_recurrent_ownership(self):
        for remaining in (
            dict(self.retired, usable_blocks=31),
            dict(self.retired, num_free_mamba_cache_blocks=6, num_used_mamba_cache_blocks=1),
            dict(self.retired, num_free_blocks=28),
        ):
            with self.subTest(remaining=remaining):
                self.assertFalse(VISION.cache_capacity_restored(self.empty, remaining))


if __name__ == "__main__":
    unittest.main()
