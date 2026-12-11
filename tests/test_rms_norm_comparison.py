import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location(
    "rms_matrix_comparator", Path(__file__).with_name("compare_rms_norm_matrices.py")
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class RmsComparisonTests(unittest.TestCase):
    def test_exact_and_mapped_comparison(self):
        with tempfile.TemporaryDirectory() as root:
            old, new = Path(root) / "old", Path(root) / "new"
            old.mkdir()
            new.mkdir()
            name = "f32_weight_f32_two_dimensional_call_full.bin"
            mapped = name.replace("call_full", "functional_full")
            (old / name).write_bytes(b"real output")
            (new / mapped).write_bytes(b"real output")
            hashes = {name: module.sha(old / name)}
            self.assertEqual(
                len(
                    module.compare_outputs(old, new, hashes, {mapped: 11}, "canonical")
                ),
                1,
            )
            (new / mapped).write_bytes(b"bad! output")
            with self.assertRaisesRegex(ValueError, "bitwise mismatch"):
                module.compare_outputs(old, new, hashes, {mapped: 11}, "canonical")
            (new / mapped).unlink()
            with self.assertRaisesRegex(ValueError, "executed observation"):
                module.compare_outputs(old, new, hashes, {mapped: 11}, "canonical")

    def test_no_self_comparison_or_unknown_mapping(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, "must differ"):
                module.compare_outputs(root, root, {}, {}, "legacy")
        with self.assertRaisesRegex(ValueError, "no explicit"):
            module.baseline_name("unexpected.bin", "canonical")

    def test_compile_success_and_shortened_run_are_not_pass(self):
        with tempfile.TemporaryDirectory() as root:
            log = Path(root) / "run.log"
            log.write_text("compile returned 0\n")
            with self.assertRaisesRegex(ValueError, "terminal matrix"):
                module.parse_run(log, "cpu", "legacy")
            log.write_text(
                'PASS only_one\n{"status":"PASS","device":"cpu","cases":55,"observations":295}\n'
            )
            with self.assertRaisesRegex(ValueError, "complete required case"):
                module.parse_run(log, "cpu", "legacy")


if __name__ == "__main__":
    unittest.main()
