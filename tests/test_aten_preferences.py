"""A trial preference requires confirmed regressions and safe assembly."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from assemble_providers import registration
from aten_pack.preferences import (
    _challenger, _fixture_layouts, _grouped, _layout, _online_contracts,
    _public_advantage, _public_trials, generate, screen,
)
from generate_contracts import read_contract


class Preferences(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.out = self.root / "trial"
        self.key = "infini.cos@1:Tensor.out"
        self.device = "cpu"
        self.forward = self.pair("sample")
        self.reverse = self.pair("sample")

    def pair(self, name):
        shared = dict(device=self.device, case=self.key + "/" + name, case_hash="a" * 64,
                      baseline="b" * 64, candidate="c" * 64)
        return [dict(shared, provider="policy_default", a1=10, a2=12, b1=20, b2=22),
                dict(shared, provider="aten." + self.key, a1=8, a2=9, b1=11, b2=13)]

    def check(self):
        return screen(self.forward, self.reverse, self.device)

    def test_one_bad_round_blocks_preference(self):
        for index, field, value in [(0, "a1", 19), (0, "a2", 21), (1, "b1", 18), (1, "b2", 21)]:
            with self.subTest(index=index, field=field):
                rows = copy.deepcopy(self.reverse)
                rows[index][field] = value
                result = screen(self.forward, rows, self.device)
                self.assertFalse(result["contracts"])

    def test_other_inputs_block_contract_wide_switch(self):
        extra = self.pair("unrelated")
        extra[1].update(b1=45, b2=44)
        self.forward.extend(extra)
        score = self.check()["contracts"][self.key]
        self.assertEqual(score["blocked_cases"], [self.key + "/unrelated"])
        self.assertTrue(score["blocked_by"])
        self.forward.pop()
        self.assertTrue(self.check()["contracts"][self.key]["blocked_by"])

    def test_inconsistent_or_incomplete_evidence(self):
        for field in ("case_hash", "candidate", "baseline", "device", "a1", "b2"):
            rows = copy.deepcopy(self.reverse)
            rows[1][field] = float("nan") if field in ("a1", "b2") else "d" * 64
            with self.subTest(field=field), self.assertRaises(ValueError):
                screen(self.forward, rows, self.device)
        with self.assertRaises(ValueError):
            screen(self.forward, self.reverse[:1], self.device)
        with self.assertRaises(ValueError):
            screen(self.forward + self.forward, self.reverse, self.device)

    def test_no_policy_or_case_specific_dispatch(self):
        report = self.check()
        generate(report, self.out)
        path = self.out / "providers/preferences.cc"
        self.assertEqual(registration(path), ("MeasuredImmediatePreferences", True))
        self.assertFalse((self.out / "package.json").exists())
        self.assertIn("INFINIOPS_ENABLE_TUNING", (self.out / "provider-package.cmake").read_text())
        source = path.read_text()
        self.assertIn("prefer<contracts::Cos>", source)
        self.assertIn("install_immediate_preference", source)
        self.assertNotIn("try_prepare_preferred", source)
        self.assertNotIn("/sample", source)
        self.assertNotIn("set_default", source)
        self.assertNotIn("catch", source)
        self.assertTrue(json.loads((self.out / "report.json").read_text())["candidate_only"])
        with self.assertRaises(FileExistsError):
            generate(report, self.out)

    def test_reset_to_default_when_native_path_changes(self):
        for i, name in enumerate((self.key, "cos")):
            report = self.check()
            out = self.root / str(i)
            generate(report, out, skip=[name])
            self.assertEqual(report["contracts"][self.key]["blocked_by"], "explicit_exclusion")
            self.assertNotIn("prefer<contracts::", (out / "providers/preferences.cc").read_text())

    def test_external_and_builtin_online_candidates(self):
        source = self.root / "backend/ops/unary/cos/variant.cc"
        source.parent.mkdir(parents=True)
        source.write_text("INFINIOPS_IMPLEMENTATION(CANDIDATE, Candidate)\n")
        self.assertEqual(_online_contracts(self.root), {"cos"})
        report = self.check()
        generate(report, self.out, exclude=["cos"])
        self.assertEqual(report["contracts"][self.key]["blocked_by"], "other_selection_strategy")
        self.assertNotIn("prefer<contracts::", (self.out / "providers/preferences.cc").read_text())


    def test_layout_equivalence_tracks_optional_lists_and_singletons(self):
        spec = dict(tensors=[dict(name="aux", optional=True), dict(name="items", list=True),
                             dict(name="output")])
        case = dict(aux=None, items=[dict(shape=[1, 4], strides=[99, 1], dtype="float16")],
                    output=dict(shape=[4], dtype="float32"))
        self.assertEqual(_layout(spec, case), ("float16", False, False))
        case["output"]["strides"] = [0]
        self.assertEqual(_layout(spec, case), ("float16", False, True))
        case["items"].append(dict(shape=[2, 0], strides=[0, 9]))
        self.assertEqual(_layout(spec, case), ("float16", True, True))
        case["views"] = {"output": "items"}
        self.assertIsNone(_layout(spec, case))

    def test_rank_is_independent_of_volume_and_optional_fields(self):
        spec = dict(tensors=[dict(name="aux", optional=True), dict(name="values", list=True)])
        def key(shape):
            return _layout(spec, dict(aux=None, values=[dict(shape=shape), dict(shape=[4])]),
                           rank=True)
        self.assertEqual(key([4])[:-1], key([2, 2])[:-1])
        self.assertEqual(key([])[-1], 0)
        score = dict(group_volume=True, group_rank=True, evidence={
            name: dict(case_hash=name, confirmed=winner, competitive=True)
            for name, winner in [("vector", True), ("matrix", False)]})
        layouts = {"vector": ("vector", key([4])), "matrix": ("matrix", key([2, 2]))}
        self.assertEqual(_grouped(score, layouts), [key([4])])
        self.assertEqual(score["groups"][0]["primary_rank"], 1)

    def test_challenger_requires_consistent_support_and_timings(self):
        direct = "aten." + self.key
        identity = ("a" * 64, "b" * 64, "c" * 64)
        score = {"evidence": {name: {"case_hash": identity[0]} for name in ("x", "y")}}
        base = {direct: (identity, (20,) * 4), "other": (identity, (12,) * 4),
                "policy_default": (identity, (1,) * 4)}
        runs = [{name: dict(base) for name in score["evidence"]} for _ in range(2)]

        def winner():
            return _challenger(self.key, score, ["x", "y"], runs, identity[1])

        self.assertEqual(winner(), "other")
        runs[1]["y"].pop("other")
        self.assertEqual(winner(), direct)
        runs[1]["y"]["other"] = (identity, (12, 12, 19, 12))
        self.assertEqual(winner(), direct)
        runs[1]["y"]["other"] = (identity[::-1], (12,) * 4)
        with self.assertRaisesRegex(ValueError, "fingerprints"):
            winner()
        runs[1]["y"] = {direct: (identity[::-1], (20,) * 4)}
        with self.assertRaisesRegex(ValueError, "mismatch"):
            winner()

    def test_public_trials_require_same_input_and_repeated_gain(self):
        base = self.forward[0]
        sample = base["case"]
        score = {"evidence": {sample: {"case_hash": base["case_hash"]}}}
        trial = dict(base, candidate="d" * 64, b1=10, b2=11)

        def wins(reverse):
            pairs, _ = _public_trials([[base], [base], [trial], [reverse]], self.device)
            return _public_advantage(score, [sample], pairs)

        self.assertTrue(wins(trial))
        self.assertFalse(wins(dict(trial, b2=24)))
        self.assertFalse(wins(dict(trial, provider="explicit")))
        with self.assertRaisesRegex(ValueError, "fingerprints"):
            wins(dict(trial, case_hash="e" * 64))
        with self.assertRaisesRegex(ValueError, "independent"):
            wins(base)

    def test_volume_and_competing_observation(self):
        spec = dict(tensors=[dict(name="x"), dict(name="y")])
        for size, bits in [(0, 0), (1, 1), (7, 3), (8, 4), (15, 4)]:
            case = dict(x=dict(shape=[size]), y=dict(shape=[size // 2]))
            self.assertEqual(_layout(spec, case, volume=True)[3:], ("float32", bits))
        self.reverse[1].update(b1=29, b2=1)
        self.forward.extend(self.pair("control"))
        self.reverse.extend(self.pair("control"))
        report = screen(self.forward, self.reverse, self.device, group_volume=True)
        obs = report["contracts"][self.key]["evidence"]
        self.assertFalse(obs[self.key + "/sample"]["competitive"])
        self.assertTrue(obs[self.key + "/control"]["confirmed"])

    def test_group_preserves_other_layouts_and_rejects_stale_cases(self):
        # Construct a target with one generated low-precision probe. The
        # generated implementation must have no dependence on sample names.
        contracts = self.root / "contracts"
        suites = self.root / "suites"
        contracts.mkdir()
        suites.mkdir()
        spec = dict(id="infini.layout_probe", version=1, overload="Tensor.out", rule="demo_v1",
                    signature=[{"read": "input_self"}, {"write": "out0"}],
                    semantics="test", limits="positive", dtypes=["float32", "float16"])
        src = contracts / "layout_probe.json"
        src.write_text(json.dumps(spec))
        self.key = "infini.layout_probe@1:Tensor.out"
        data = suites / src.name
        fixture = dict(name="first", input_self=dict(shape=[2], values=[2, 3]),
                       out0=dict(shape=[2], values=[-1, -1], expected=[2, 3]), attributes={})
        data.write_text(json.dumps(dict(contract=self.key, component=dict(format="tensor_cases"),
                                        cases=[fixture])))
        layouts = _fixture_layouts(read_contract(src), [data])
        self.assertEqual(len(layouts), 2)
        first, second = [], []
        for case, (digest, layout) in layouts.items():
            for run in (first, second):
                row, direct = self.pair(case.split("/")[1])
                row["case_hash"] = direct["case_hash"] = digest
                if layout[0] == "float32":
                    direct.update(b1=50, b2=40)
                run.extend([row, direct])
        report = screen(first, second, self.device, group_layout=True)
        generate(report, self.out, contracts=[contracts])
        self.assertEqual(report["contracts"][self.key]["groups"],
                         [dict(dtype="float16", empty=False, strided=False)])
        code = (self.out / "providers/preferences.cc").read_text()
        self.assertIn("l.primary == DataType::kFloat16", code)
        self.assertNotIn("l.primary == DataType::kFloat32", code)
        self.assertNotIn("dtype_float32", code)
        ranked = screen(first, second, self.device, group_rank=True)
        root = self.root / "ranked"
        generate(ranked, root, contracts=[contracts])
        self.assertIn("l.primary_rank == 1", (root / "providers/preferences.cc").read_text())
        observed = []
        for row in first:
            if row["provider"] == "policy_default":
                continue
            same = dict(row, baseline=ranked["candidate"], candidate="9" * 64)
            observed.extend([same, dict(same, provider="alternate", a1=1, a2=1, b1=1, b2=1)])
        extra = self.root / "competition"
        generate(copy.deepcopy(ranked), extra, contracts=[contracts],
                 competition=(observed, copy.deepcopy(observed)))
        self.assertIn('"alternate"', (extra / "providers/preferences.cc").read_text())
        for row in observed:
            if row["provider"] == "alternate":
                row["provider"] = 'bad"input'
        with self.assertRaisesRegex(ValueError, "invalid provider ID"):
            generate(copy.deepcopy(ranked), self.root / "invalid", contracts=[contracts],
                     competition=(observed, copy.deepcopy(observed)))
        for row in first + second:
            row["case_hash"] = "f" * 64
        report = screen(first, second, self.device, group_layout=True)
        generate(report, self.root / "stale", contracts=[contracts])
        self.assertEqual(report["contracts"][self.key]["blocked_by"], "unverified_fixtures")

if __name__ == "__main__":
    unittest.main()
