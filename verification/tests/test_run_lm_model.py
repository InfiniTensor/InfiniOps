"""Evidence classifier tests; no actual model execution is implied."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location(
    "run_lm_model", Path(__file__).resolve().parents[1] / "tools/run_lm_model.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ModelEvidenceTests(unittest.TestCase):
    def step(self, mode="eager", segments=0, finite=True, greedy=True):
        return {
            "logits_finite": finite,
            "greedy_matches_logits": greedy,
            "execution_report": {"mode": mode, "device_graph_segments": segments},
        }

    def test_graph_flag_alone_cannot_qualify_device_graph(self):
        result = MODULE.classify_steps([self.step(), self.step("host_replay")], True)
        self.assertEqual(result, ("FUNCTIONAL_GRAPH_FALLBACK", False))

    def test_device_graph_requires_real_positive_segment_count(self):
        self.assertEqual(
            MODULE.classify_steps([self.step(), self.step("device_graph", 0)], True)[1],
            False,
        )
        self.assertEqual(
            MODULE.classify_steps([self.step(), self.step("device_graph", 1)], True),
            ("REPRESENTATIVE_FUNCTIONAL_COMPLETED", True),
        )

    def test_bad_logits_or_non_greedy_sampling_rejected(self):
        for value in (self.step(finite=False), self.step(greedy=False)):
            with self.assertRaises(ValueError):
                MODULE.classify_steps([self.step(), value], False)
        with self.assertRaises(ValueError):
            MODULE.classify_steps([self.step()], False)

    def test_locked_input_change_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "config.json").write_text("original")
            files = MODULE.tree_manifest(root)
            lock = {"files": files, "manifest_sha256": MODULE.manifest_digest(files)}
            MODULE.verify_tree(lock, root)
            (root / "weight.bin").write_bytes(b"added")
            with self.assertRaisesRegex(ValueError, "changed"):
                MODULE.verify_tree(lock, root)

    def test_output_cannot_pollute_read_only_model_or_environment(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            model = root / "model"
            model.mkdir()
            for output in (model, model / "results", root):
                with self.assertRaisesRegex(ValueError, "overlap"):
                    MODULE.isolated_output(output, [model])
            self.assertEqual(
                MODULE.isolated_output(root / "output", [model]),
                (root / "output").resolve(),
            )


if __name__ == "__main__":
    unittest.main()
