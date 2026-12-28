"""Independent numerical checks for generated ATen provider fixtures."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

try:
    import torch
except ImportError:
    torch = None
else:
    from aten_pack import properties


@unittest.skipIf(torch is None, "requires an optional CPU Torch installation")
class TestProperties(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)

    def test_reference_invariants_and_rng_isolation(self):
        before = torch.get_rng_state().clone()
        report = properties.run("cpu", [])
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(len(report["results"]), 13)
        for row in report["results"]:
            self.assertEqual(row["status"], "pass", row)
            if row["schema"] in properties._RANDOM:
                self.assertTrue(row["metrics"]["state_advanced"])
                self.assertTrue(row["metrics"]["rejection_preserved"])

    def test_rejected_call_consuming_entropy_fails_and_restores(self):
        def invalid(*_):
            torch.rand(4)
            raise ValueError("bad input")

        before = torch.get_rng_state().clone()
        with patch.object(properties, "_operation", return_value=invalid):
            with self.assertRaisesRegex(ValueError, "RNG advanced on argument rejection"):
                properties.sampling("bernoulli", torch.device("cpu"))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_matrix_invariants_accept_sign_choices_but_reject_bad_geometry(self):
        q = torch.diag(torch.tensor([-1., 1., -1.], dtype=torch.float64))
        self.assertEqual(properties._orthogonal(q), 0.)
        with self.assertRaisesRegex(ValueError, "relative residual"):
            properties._orthogonal(q * 2.)
        with self.assertRaisesRegex(ValueError, "singular values"):
            properties._spectrum(torch.tensor([3., 1., 2.]), q)
        with self.assertRaisesRegex(ValueError, "relative residual"):
            properties._spectrum(torch.tensor([2., 1., 1.]), q)

    def test_degenerate_sampling_is_not_a_distribution(self):
        constant = torch.zeros(properties._SAMPLES, dtype=torch.float64)
        for op in ("bernoulli", "multinomial", "normal.Tensor_float", "random.to"):
            with self.subTest(op=op), self.assertRaises(ValueError):
                properties._distribution(op, [constant])

    def test_only_assembled_overloads_run(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "manifest.json").write_text(json.dumps(dict(
                torch=str(torch.__version__), device="cpu",
                vjp=["derivative"],
                generated=dict(derivative="aten::linalg_qr(Tensor A, str mode='reduced') -> (Tensor, Tensor)",
                               example="aten::linalg_qr(Tensor A, str mode='reduced') -> (Tensor, Tensor)",
                               other="aten::bernoulli.out(Tensor self, *, Tensor(a!) out) -> Tensor(a!)"))))
            report = properties.run("cpu", [folder])
            self.assertEqual([row["key"] for row in report["results"]], ["example"])
            self.assertIn("bernoulli", report["missing_from_packages"])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                properties.run("cpu", [folder, folder])
            with self.assertRaisesRegex(ValueError, "target"):
                properties._selection([folder], "nvidia")


if __name__ == "__main__":
    unittest.main()
