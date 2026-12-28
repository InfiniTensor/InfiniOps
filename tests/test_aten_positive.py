"""Mandatory ATen samples must survive target precision filtering."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from aten_additional import fixtures as extra, generate as additional, mutation, pairs
    from aten_pack import fixtures, positive
    from aten_pack.generate import lower
    from runner_codegen import canonical_case_hash


@unittest.skipIf(torch is None, "optional PyTorch CPU SDK")
class MandatoryExamples(unittest.TestCase):
    def sample(self, fn, *args, backward=False):
        op = fn._schema
        sample = (fixtures._encode([args, {}]), None)
        spec, suite, *_ = lower("example", op, sample, backward=backward)
        before = copy.deepcopy(suite["cases"])
        hashes = [canonical_case_hash(suite["contract"], case) for case in before]
        self.assertTrue(positive.augment("example", op, spec, suite, lower))
        self.assertFalse(positive.augment("example", op, spec, suite, lower))
        self.assertEqual(before, suite["cases"][:2])
        self.assertEqual(hashes, [canonical_case_hash(suite["contract"], c) for c in suite["cases"][:2]])
        self.assertEqual(suite["cases"][2]["name"], "alternate")
        return suite["cases"][0], suite["cases"][2]

    def test_forward_recomputes_nonlinear_result_and_preserves_indices(self):
        _, y = self.sample(torch.ops.aten.square.default, torch.tensor([2., -4.]))
        self.assertEqual(y["input_self"]["values"], [1., -2.])
        self.assertEqual(y["out0"]["expected"], [1., 4.])
        x, y = self.sample(torch.ops.aten.index_select.default, torch.arange(4.), 0,
                           torch.tensor([3, 2]))
        self.assertEqual(x["input_index"], y["input_index"])
        self.assertEqual(y["out0"]["expected"], [1.5, 1.])

    def test_factory_updates_output_metadata(self):
        x, y = self.sample(torch.ops.aten.eye.m, 3, 4)
        self.assertNotEqual(x["attributes"], y["attributes"])
        self.assertEqual(y["out0"]["shape"], [4, 4])
        self.assertEqual(y["out0"]["expected"], torch.eye(4).flatten().tolist())

    def test_gradient_is_linear_in_cotangent(self):
        x, y = self.sample(torch.ops.aten.square.default, torch.tensor([2., -4.]), backward=True)
        self.assertEqual(x["input_self"], y["input_self"])
        self.assertEqual(y["cotangents"][0]["values"], [-.25, -.75])
        self.assertEqual(y["out0"][0]["expected"], [-1., 6.])

    def test_replay_rejects_expanded_dtype_domain(self):
        op = torch.ops.aten.square.default._schema
        sample = (fixtures._encode([[torch.tensor([2.])], {}]), None)
        spec, suite, *_ = lower("example", op, sample)
        before = copy.deepcopy(suite)

        def changed(*args):
            result = lower(*args)
            result[0]["dtypes"].append("float64")
            return result

        with self.assertRaisesRegex(ValueError, "typed contract"):
            positive.augment("example", op, spec, suite, changed)
        self.assertEqual(suite, before)

    def test_mutation_uses_initial_values(self):
        name = "bitwise_and_scalar_inplace"
        row = mutation.catalogue()[name]
        spec, suite, *_ = mutation.lower(name, row["schema"])
        self.assertTrue(additional.augment(name, row, spec, suite))
        t = suite["cases"][-1]["self"]
        self.assertEqual(t["expected"], [v & 2 for v in t["values"]])

    def test_pair_and_deterministic_rng_keep_oracles(self):
        name = "conj_physical_pairs"
        row = pairs.catalogue()[name]
        spec, suite, *_ = pairs.lower(name, row)
        self.assertTrue(additional.augment(name, row, spec, suite))
        case = suite["cases"][-1]
        self.assertEqual(case["out0"]["expected"],
                         [(-v if i % 2 else v) for i, v in enumerate(case["input_self"]["values"])])
        state = torch.get_rng_state()
        row = extra.catalogue()["multinomial"]
        spec, suite, *_ = extra.lower("multinomial", row)
        self.assertTrue(additional.augment("multinomial", row, spec, suite))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(suite["cases"][-1]["out0"]["expected"], [0, 1])


if __name__ == "__main__":
    unittest.main()
