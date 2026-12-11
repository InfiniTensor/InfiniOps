"""Reject Eagle traces that fail to demonstrate a physical KV-page release."""

import importlib.util
from pathlib import Path
import tempfile
import unittest


tool = Path(__file__).resolve().parents[1] / "tools" / "validate_lm_eagle.py"
spec = importlib.util.spec_from_file_location("eagle_test_subject", tool)
eagle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eagle)


class EagleVerificationTests(unittest.TestCase):
    def test_target_fixture_supplies_the_config_class_used_by_the_fixed_processor(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "target"
            draft = Path(tmp) / "draft"
            target.mkdir()
            draft.mkdir()
            config = {"model_type": "minicpm4", "hidden_size": 32, "max_position_embeddings": 512}
            eagle.write_fixture_config(target, config)
            eagle.write_fixture_config(draft, {"model_type": "minicpm_eagle", "max_position_embeddings": 2048})
            self.assertEqual(eagle.read(target / "config.json"), {
                **config, "max_position_embeddings": 1024,
                "auto_map": {"AutoConfig": "eagle_fixture_config.MiniCPM4FixtureConfig"},
            })
            self.assertEqual(config["max_position_embeddings"], 512)
            source = (target / "eagle_fixture_config.py").read_text(encoding="utf-8")
            self.assertIn('    model_type = "minicpm4"', source)
            compile(source, "eagle_fixture_config.py", "exec")
            self.assertEqual(eagle.read(draft / "config.json"),
                             {"model_type": "minicpm_eagle", "max_position_embeddings": 2048})
            self.assertFalse((draft / "eagle_fixture_config.py").exists())

    def trace(self, released):
        return [
            {"type": "draft", "source": 10, "proposal": [9, 9], "target": 5, "verified": False, "output": [5]},
            {"type": "draft", "source": 5, "proposal": [6, 9, 9, 9], "target": 6, "verified": True, "output": [6, 7]},
            {"type": "draft", "source": 7, "proposal": [8] * 4, "target": 8, "verified": True, "output": [8] * 5},
            {"type": "commit", "first_prompt_tail": 5, "base": 255, "drafts": 4, "keep": 256,
             "before": [4], "reserved": [4, 5], "published": [4], "released": released},
        ]

    def test_requires_release_in_allocator(self):
        self.assertEqual(eagle.verify_trace(self.trace([5])), {"draft_observations": 3, "kv_commits": 1})
        with self.assertRaisesRegex(RuntimeError, "remain owned"):
            eagle.verify_trace(self.trace([]))

    def test_token_match_alone_is_not_speculative_coverage(self):
        with self.assertRaisesRegex(RuntimeError, "must execute"):
            eagle.verify_trace(self.trace([5])[:-1])
