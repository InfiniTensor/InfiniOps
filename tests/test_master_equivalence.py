"""Adversarial tests for overload and evidence joins. No Torch installation required."""

import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import verify_master_equivalence as audit


class EquivalenceTests(unittest.TestCase):
    def setUp(self):
        self.mapping = [dict(master="foo", overload="1", next="foo", has_candidate="1")]
        self.signatures = [dict(master="foo", overload="1", master_parameters="Tensor input",
                                master_ATen_projection="aten::foo.first")]
        self.routes = [dict(platform="dev", contract="infini.foo@1:Tensor.out",
                            schema="aten::foo.second(Tensor x) -> Tensor")]
        self.samples = [dict(device="dev", case="infini.foo@1:Tensor.out/dense", status="pass",
                             case_hash="a" * 64, library="b" * 64, plan="1", public="2")]
        self.probe = dict(master="foo", overload="1", signature="Tensor input",
                          master_schema="aten::foo.first", case=self.samples[0]["case"],
                          case_hash="a" * 64, library="c" * 64, torch="v1", platform="cpu",
                          status="pass", digest="d" * 64, provider_sha256="e" * 64, elements="2")

    def run_audit(self, **kwargs):
        targets = audit.target_evidence(self.routes, self.samples, "dev")
        return audit.audit(self.mapping, self.signatures, targets, **kwargs)[0]

    def test_independent_master_declarations(self):
        binding = dict(name="foo", overload=1, args=[["input", "Tensor"]], key="aten::foo.first")
        audit.verify_signatures(self.signatures, [binding])
        for key, value in (("overload", 2), ("name", "bar"), ("args", [["other", "Tensor"]]),
                           ("key", "aten::foo.second")):
            with self.subTest(field=key), self.assertRaises(ValueError):
                audit.verify_signatures(self.signatures, [dict(binding, **{key: value})])

    def test_positive_and_name_are_not_equivalence(self):
        result = self.run_audit()
        self.assertEqual(result["same_schema_key"], 0)
        self.assertEqual(result["evidence"], "target_sample_only")
        self.signatures[0]["master_ATen_projection"] = "aten::foo.second"
        self.assertEqual(self.run_audit()["evidence"], "target_sample_only")

    def test_reference_strength(self):
        result = self.run_audit(probes=[self.probe], poisoned=[self.probe])
        self.assertEqual(result["evidence"], "shared_golden_sample")
        result = self.run_audit(probes=[self.probe], poisoned=[dict(self.probe, digest="0" * 64)])
        self.assertEqual(result["evidence"], "initialization_sensitive")
        failed = dict(self.probe, status="failed", reason="unavailable")
        self.assertEqual(self.run_audit(probes=[failed], poisoned=[failed])["evidence"], "reference_error")

    def test_missing_and_conflicting_probes(self):
        for key, value in (("signature", "Tensor other"), ("master_schema", "aten::foo.second"),
                           ("case_hash", "0" * 64), ("library", "1" * 64), ("elements", "0"),
                           ("provider_sha256", "2" * 64), ("overload", "2")):
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.run_audit(probes=[self.probe], poisoned=[dict(self.probe, **{key: value})])
        with self.assertRaises(ValueError):
            self.run_audit(probes=[self.probe], poisoned=[])

    def test_duplicate_or_missing_overloads(self):
        self.mapping.append(dict(self.mapping[0], overload="2"))
        with self.assertRaises(ValueError):
            self.run_audit()
        self.signatures.append(dict(self.signatures[0], overload="2"))
        with self.assertRaises(ValueError):
            self.run_audit(direct={"foo": 4})
        self.mapping.append(self.mapping[0])
        with self.assertRaises(ValueError):
            self.run_audit()

    def test_other_target_and_wrong_registration(self):
        self.mapping[0]["next"] = "bar"
        with self.assertRaises(ValueError):
            self.run_audit(probes=[self.probe], poisoned=[self.probe])
        self.routes[0]["contract"] = "infini.bar@1:Tensor.out"
        with self.assertRaises(ValueError):
            self.run_audit()

    def test_non_pass_and_invalid_measurements(self):
        for field, value in (("case_hash", ""), ("library", "q" * 64), ("public", "nan"),
                             ("plan", "0"), ("status", "expected_rejection")):
            original = self.samples[0]
            self.samples[0] = dict(original, **{field: value})
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.run_audit()
            self.samples[0] = original

    @staticmethod
    def direct_log():
        events = []
        for iteration in (1, 2):
            for version, build in (("m", "a"), ("n", "b")):
                events.extend([
                    dict(event="start", version=version, round=iteration, dll=build * 64,
                         client=build * 64, inputs="c" * 64, torch="v1", gpu="1"),
                    dict(event="ok", op="foo", dtype="float32", shape=[1], input_sha256="a" * 64,
                         output_sha256="b" * 64, reference_sha256="b" * 64),
                    dict(event="summary", passed=1, failed=0),
                ])
        return events

    @staticmethod
    def direct(events):
        return audit.direct_samples(map(json.dumps, events), "m", "n", "b" * 64)

    def test_direct_samples_count_once_per_input(self):
        result = self.run_audit(direct=self.direct(self.direct_log()))
        self.assertEqual(result["paired_device"], 1)
        self.assertEqual(result["evidence"], "paired_device_sample")

    def test_runner_tolerance_does_not_imply_bitwise_equality(self):
        events = self.direct_log()
        for i in (4, 10):
            events[i].update(output_sha256="e" * 64, max_abs=0.001)
        pairs = audit.device_pairs(map(json.dumps, events), "m", "n", "b" * 64)
        self.assertEqual(len(pairs), 1)
        self.assertFalse(pairs[0]["exact"])
        self.assertEqual(pairs[0]["after_max_abs"], 0.001)
        with self.assertRaises(ValueError):
            self.direct(events)
        for change in (dict(reference_sha256="f" * 64), dict(input_sha256="a" * 63 + "b"),
                       dict(max_abs=float("nan")), dict(max_abs=-1.0)):
            changed = copy.deepcopy(events)
            for i in (4, 10):
                changed[i].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit.device_pairs(map(json.dumps, changed), "m", "n", "b" * 64)
        for i in (1, 7):
            events[i].update(output_sha256="e" * 64, max_abs=0.001)
        pair, = audit.device_pairs(map(json.dumps, events), "m", "n", "b" * 64)
        self.assertTrue(pair["exact"])
        self.assertFalse(pair["matches_oracle"])
        with self.assertRaises(ValueError):
            self.direct(events)

    def test_wrong_device_input_output_and_incomplete_runs(self):
        events = self.direct_log()
        for short in (events[:-1], events[:-3], events[:6], events + events[:3]):
            with self.assertRaises(ValueError):
                self.direct(short)
        for index, field, value in ((3, "gpu", "2"), (0, "dll", "b" * 64), (2, "failed", 1),
                                    (1, "input_sha256", "d" * 64), (4, "shape", [2]),
                                    (4, "output_sha256", "e" * 64), (4, "dtype", "float64")):
            changed = copy.deepcopy(events)
            changed[index][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.direct(changed)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        case = dict(case="infini.foo@1:Tensor.out/a", case_hash="a"*64)
        item = dict(**case, status="pass", device="nvidia", build_expected_sdk={"sha256": "b"*64})
        self.records = [
            dict(record="run_manifest", required_selected_cases=1, required_selected=[case],
                 explicit_stream=True),
            dict(**item, entry="provider", provider="vendor.kernel", synchronized_call_us=[1]),
            dict(**item, entry="functional_default", provider="policy_default",
                 synchronized_functional_us=[2]),
            dict(record="run_summary", status="development_pass"),
        ]
        self.probes = [dict(**case, master="foo", overload="1", signature="Tensor x",
                            torch="example", library="c"*64, provider_sha256="d"*64,
                            elements=1, digest="e"*64, trial=trial, status="pass")
                       for trial in ("normal", "poison")]

    def samples(self, rows=None):
        return audit.runner_samples(map(json.dumps, rows or self.records), "nvidia", "b"*64)

    def test_fresh_identity_and_complete_entry_pair(self):
        self.assertEqual(audit.matched_replays(self.probes, self.samples())[0]["evidence"],
                         "shared_golden_sample")
        self.assertEqual(self.samples(self.records[:2] + self.records[3:]), {})
        for i, replacement in ((0, dict(explicit_stream=False)), (1, dict(case_hash="f"*64)),
                               (1, dict(build_expected_sdk={"sha256": "c"*64})),
                               (1, dict(provider="policy_default")), (2, dict(synchronized_functional_us=[])),
                               (3, dict(status="failed"))):
            rows = copy.deepcopy(self.records)
            rows[i].update(replacement)
            with self.assertRaises(ValueError):
                self.samples(rows)
        with self.assertRaises(ValueError):
            self.samples(self.records[:-1])

    def test_runner_counts_and_target_identity(self):
        extra = dict(self.records[1], status="not_qualified", provider="vendor.other")
        summary = dict(self.records[-1], executed_invocations=2, expected_rejections=0)
        records = self.records[:-1] + [extra, summary]
        self.assertEqual(self.samples(records), self.samples())
        for field in ("executed_invocations", "expected_rejections", "unsupported_cases"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.samples(records[:-1] + [dict(summary, **{field: 7})])
        for field in ("target_library", "target_device"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.matched_replays([self.probes[0], dict(self.probes[1], **{field: "x"})],
                                      self.samples())

    def test_unpaired_and_different_control_are_not_equivalent(self):
        self.assertEqual(audit.matched_replays(self.probes, {})[0]["evidence"], "unpaired")
        with self.assertRaises(ValueError):
            audit.matched_replays(self.probes[:1], self.samples())
        self.probes[1]["digest"] = "f"*64
        self.assertEqual(audit.matched_replays(self.probes, self.samples())[0]["evidence"],
                         "initialization_sensitive")
        with self.assertRaises(ValueError):
            audit.matched_replays(self.probes + [dict(self.probes[0], trial="other")], self.samples())


if __name__ == "__main__":
    unittest.main()
