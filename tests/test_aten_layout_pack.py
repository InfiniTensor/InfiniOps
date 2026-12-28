"""Exercise component layouts, SDK gates and independent reference values."""
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional ATen SDK")
class LayoutTests(unittest.TestCase):
    def test_sparse_physical_outputs(self):
        import torch
        from aten_layout_pack import cases, generate

        def value(x, key="values"):
            return torch.tensor(x[key], dtype=getattr(torch, x["dtype"])).reshape(x["shape"])

        for name, (_, kind, reads, writes, *_) in generate.OPS.items():
            if not kind or not generate.available(generate.OPS[name][0], kind, "CPU"):
                continue
            for case in cases.fixtures(name, reads.split(), writes.split())[:3]:
                with self.subTest(name=name, case=case["name"]):
                    x = {k: value(case[k]) for k in reads.split()}
                    if kind == "Sparse":
                        a = torch.sparse_coo_tensor(x["indices"], x["values"], (4, 2), check_invariants=True)
                        if name == "sparse_hybrid_mm":
                            y = torch.hspmm(a, x["right"])
                        else:
                            base = torch.sparse_coo_tensor(x["base_indices"], x["base_values"], (4, 3),
                                                           check_invariants=True)
                            y = torch.sspaddmm(base, a, x["right"], alpha=1.5, beta=-2.)
                        outputs = y._indices(), y._values()
                    else:
                        base = torch.sparse_csr_tensor(x["offsets"], x["columns"], x["values"],
                                                       (4, 3), check_invariants=True)
                        y = torch.sparse.sampled_addmm(base, x["lhs"], x["right"], alpha=1.5, beta=-2.)
                        outputs = y.crow_indices(), y.col_indices(), y.values()
                    self.assertEqual(len(writes.split()), len(outputs))
                    for key, actual in zip(writes.split(), outputs):
                        torch.testing.assert_close(actual, value(case[key], "expected"), rtol=0, atol=0)

    def test_tiled_physical_addresses(self):
        import torch
        from aten_layout_pack import cases
        for h, w, t in [(16, 16, torch.float16), (16, 16, torch.bfloat16), (2, 3, torch.float32),
                        (1, 2, torch.float32), (3, 1, torch.float32)]:
            data = cases.tiled_case("pack_matrix_tiles", t, h, w)
            x, y = data["input"], data["out"]
            rows, cols = x["shape"]
            for i in range(rows):
                for j in range(cols):
                    tile = (j // w) * (rows // h) + i // h
                    offset = (tile * h + i % h) * w + j % w
                    self.assertEqual(y["expected"][offset], x["values"][i * cols + j])

    def test_bad_indices_and_explicit_zero(self):
        import torch
        coo = torch.ops.aten._validate_sparse_coo_tensor_args.default
        csr = torch.ops.aten._validate_sparse_csr_tensor_args.default
        x = torch.tensor([0., 3.])
        coo(torch.tensor([[1, 1], [1, 1]]), x, [2, 2])
        csr(torch.tensor([0, 0, 2]), torch.tensor([0, 1]), x, [2, 2])
        for bad in ([[0, -1], [0, 1]], [[0, 1], [1, 2]], [[0, 3], [0, 1]]):
            with self.assertRaises(RuntimeError):
                coo(torch.tensor(bad), x, [2, 2])
        for p, j in [([1, 1, 2], [0, 0]), ([0, 2, 1], [0, 1]), ([0, 1, 2], [0, 2]),
                     ([0, 0, 2], [1, 0]), ([0, 2, 2], [0, 0]), ([0, 1, 2], [-1, 0])]:
            with self.assertRaises(RuntimeError):
                csr(torch.tensor(p), torch.tensor(j), x, [2, 2])

    def test_dense_registration_cannot_admit_sparse_layout(self):
        from aten_layout_pack import generate
        with patch.object(generate, "registered", side_effect=lambda name, key: key == "CPU"):
            for name, kind, *_ in generate.OPS.values():
                if kind:
                    self.assertFalse(generate.available(name, kind, "CPU"))

    def test_offline_inventory_requires_exact_target_and_layout_keys(self):
        import torch
        from aten_layout_pack import generate
        schema = lambda op: str(op._schema)
        entries = {schema(torch.ops.aten.empty.memory_format): ["CUDA"],
                   schema(torch.ops.aten.copy_.default): ["CompositeExplicitAutograd"],
                   schema(torch.ops.aten.mm.default): ["CUDA"],
                   schema(torch.ops.aten.hspmm.default): ["CUDA"]}
        sdk = dict(device="nvidia", torch="test", registrations=entries)
        with TemporaryDirectory() as tmp, patch.object(generate, "probe", side_effect=AssertionError):
            root = Path(tmp)
            with self.assertRaises(ValueError):
                generate.generate(root/"wrong", "cpu", "CUDA", inventory=sdk)
            metadata = generate.generate(root/"right", "nvidia", "CUDA", inventory=sdk)
            self.assertEqual(set(metadata["generated"]), {"pack_matrix_tiles"})
            self.assertIn("sparse_hybrid_mm", metadata["unavailable"])
            self.assertIn("matmul_tiled_rhs", metadata["unavailable"])

    def test_sparse_probe_is_isolated_from_the_dense_inventory(self):
        from aten_pack.probe import probe
        from aten_layout_pack import generate
        sdk = probe("cpu", layouts=True)
        self.assertEqual(sdk["registrations"], probe("cpu")["registrations"])
        self.assertFalse(any(k.startswith("Sparse") for keys in sdk["registrations"].values() for k in keys))
        with TemporaryDirectory() as temp:
            live = generate.generate(Path(temp)/"live", "cpu", "CPU")
            offline = generate.generate(Path(temp)/"offline", "cpu", "CPU", inventory=sdk)
            self.assertEqual(live, offline)

    def test_package_and_backend_checks(self):
        import torch
        from aten_layout_pack import generate
        with TemporaryDirectory() as temp:
            p = Path(temp) / "pack"
            with self.assertRaises(ValueError):
                generate.generate(p, "cpu", "CUDA")
            with patch.object(torch.backends.mkldnn, "is_available", return_value=False):
                info = generate.generate(p, "cpu", "CPU", standalone_pool=True)
            self.assertIn("adaptive_avg_pool2d", info["unavailable"])
            self.assertTrue(info["trial"])
            self.assertTrue({"pack_matrix_tiles", "matmul_tiled_rhs"} <= info["generated"].keys())
            for key in info["generated"]:
                suite = json.loads((p / "suites/functional" / (key + ".json")).read_text())
                self.assertEqual(suite["contract"], "infini." + key + "@1:Tensor.out")
                self.assertEqual(sum(c.get("expect_reject") == "contract" for c in suite["cases"]), 3)


if __name__ == "__main__":
    unittest.main()
