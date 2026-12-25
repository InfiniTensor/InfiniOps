import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "verify_cuda_package", ROOT / "tools/verify_cuda_package.py"
)
VERIFY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VERIFY)
CASE_SPEC = importlib.util.spec_from_file_location(
    "cuda_cases", ROOT / "examples/external_cuda/consumer/generate_cases.py"
)
CASES = importlib.util.module_from_spec(CASE_SPEC)
CASE_SPEC.loader.exec_module(CASES)


class PackageEvidenceTests(unittest.TestCase):
    def test_single_cuda_file_contains_kernel_launcher_helper_and_one_anchor(self):
        body, inputs = VERIFY.single_file_variant(ROOT / "examples/external_cuda")
        self.assertEqual(
            set(inputs),
            {"launch.h", "launch_config.cc", "rms_kernel.cu", "rms_norm.cc"},
        )
        self.assertEqual(body.count("INFINIOPS_IMPLEMENTATION(GROUP, external_nvidia_rms_norm_single)"), 1)
        self.assertIn("__global__", body)
        self.assertIn("rows<<<", body)
        self.assertIn("int launch_threads()", body)
        self.assertIn("external.nvidia.rms_norm.single", body)
        self.assertIn("external_single_rms::launch", body)
        self.assertNotIn('#include "launch.h"', body)

    def test_existing_or_overlapping_evidence_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sdk = root / "sdk"
            sdk.mkdir()
            with self.assertRaises(FileExistsError):
                VERIFY.assert_new_work(sdk, (sdk,))
            with self.assertRaises(ValueError):
                VERIFY.assert_new_work(sdk / "new", (sdk,))
            with self.assertRaises(ValueError):
                VERIFY.assert_new_work(root / "new", (root / "new/subdir",))
            VERIFY.assert_new_work(root / "work", (sdk,))

    def test_fixture_transports_all_installed_goldens_and_no_native_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "cases.h"
            CASES.generate(
                ROOT / "suites/normalization/rms_norm.json", output
            )
            generated = output.read_text()
            self.assertIn("three_dimensional_padded_rows", generated)
            self.assertIn("signed_weight_eps_quarter", generated)
            self.assertIn("zero_input_positive_eps", generated)
            self.assertIn("single_feature_eps_zero", generated)
            wrong = Path(temp) / "wrong.json"
            wrong.write_text('{"contract":"other@1","cases":[{}]}')
            with self.assertRaises(ValueError):
                CASES.generate(wrong, output)

    def test_fingerprint_detects_source_content_addition_and_removal(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "A.cu").write_text("one")
            before = VERIFY.fingerprint(root)
            (root / "A.cu").write_text("two")
            self.assertNotEqual(before, VERIFY.fingerprint(root))
            (root / "A.cu").write_text("one")
            self.assertEqual(before, VERIFY.fingerprint(root))
            (root / "helper.cc").write_text("helper")
            self.assertNotEqual(before, VERIFY.fingerprint(root))
            (root / "A.cu").unlink()
            self.assertNotIn("A.cu", VERIFY.fingerprint(root))


if __name__ == "__main__":
    unittest.main()
