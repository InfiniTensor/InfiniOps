"""Focused checks of schema, alias, sampling and evidence boundaries."""
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch SDK")
class AdditionalATen(unittest.TestCase):
    def test_quarantine_only_removes_known_signatures(self):
        from aten_additional import generate, pairs
        name, row = next(iter(pairs.catalogue().items()))
        schema = row["schema"]
        target = dict(device="cpu", torch="2", registrations={schema: ["CPU"]})
        profile = dict(device="cpu", torch="2", probe_library="a"*64, blocked={})
        with TemporaryDirectory() as temp:
            out = Path(temp) / "screened"
            generate.generate(out, target, section="pairs",
                              profile=dict(profile, quarantine={schema: "external stream not verified"}))
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertFalse(manifest["generated"])
            self.assertIn("quarantined", manifest["unavailable"][name])
            for i, data in enumerate(({"unknown": "stale"}, {schema: ""}, [schema])):
                with self.assertRaisesRegex(ValueError, "invalid trial quarantine"):
                    generate.generate(Path(temp) / str(i), target, section="pairs",
                                      profile=dict(profile, quarantine=data))

    def test_storage_mutations_are_not_pointwise(self):
        from aten_additional import mutation
        with self.assertRaisesRegex(ValueError, "reviewed"):
            mutation.lower("set_inplace", "aten::set_.source_Tensor(Tensor(a!) self, Tensor source) -> Tensor(a!)")

    def test_signature_and_same_storage(self):
        import torch
        from aten_additional import mutation
        for malformed in (
            "aten::foo_(Tensor self, Tensor(b!) other) -> Tensor(b!)",
            "aten::foo_(Tensor(a!) self, Tensor(b!) other) -> Tensor(a!)",
            "aten::foo_(Tensor(a!) self) -> Tensor",
            "aten::foo_(Tensor(a!) self) -> Tensor(b!)",
        ):
            with self.assertRaises(ValueError):
                mutation.validate_schema(torch._C.parse_schema(malformed))
        schema = str(torch.ops.aten.mul_.Tensor._schema)
        spec, suite, _, body, _ = mutation.lower("mul_inplace", schema)
        self.assertEqual(spec["signature"], [{"readwrite": "self"}, {"read": "input_other"}])
        self.assertNotIn("copy_", body)
        self.assertNotIn("boxed::Results", body)
        self.assertIn("op.callBoxed", body)
        failures = {c["name"] for c in suite["cases"] if c.get("expect_reject")}
        self.assertEqual(failures, {"overlapping_destination", "would_resize_self"})
        for case in suite["cases"]:
            if case.get("expect_reject"):
                self.assertEqual(case["self"]["values"], case["self"]["expected"])

    def test_aliases_match_mutations(self):
        import torch
        from aten_additional import mutation
        for row in mutation.catalogue().values():
            op = torch._C.parse_schema(row["schema"])
            canonical = getattr(getattr(torch.ops.aten, op.name[6:]), op.overload_name)
            for name in row["aliases"]:
                base, variant = name.removeprefix("aten::").split(".")
                alias = getattr(getattr(torch.ops.aten, base), variant)
                for broadcast in [False, True]:
                    values = mutation.arguments(op, torch.float32, broadcast)
                    x = values.pop("self")
                    y = x.clone()
                    self.assertIs(canonical(x, **values), x)
                    self.assertIs(alias(y, **values), y)
                    torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_sampling_reference_preserves_state(self):
        import torch
        from aten_additional import fixtures
        initial = torch.get_rng_state()
        row = fixtures.catalogue()["bernoulli"]
        spec, suite, _, _, _ = fixtures.lower("bernoulli", row)
        self.assertIn("generator", spec["limits"])
        self.assertEqual(suite["cases"][0]["out0"]["expected"], [0, 1, 1, 0])
        self.assertTrue(torch.equal(initial, torch.get_rng_state()))

    def test_trial_rejects_drift_and_missing_observations(self):
        import torch
        from aten_additional import generate
        from aten_pack.qualify import checksum
        with TemporaryDirectory() as root:
            out = Path(root) / "extra"
            target = dict(torch=torch.__version__, device="cpu", registrations={
                str(torch.ops.aten.mul_.Tensor._schema): ["CPU"],
                "aten::eq_.Tensor(Tensor(a!) self, Tensor operand) -> Tensor(a!)": ["CPU"]})
            generate.generate(out, target)
            data = json.loads((out / "manifest.json").read_text())
            self.assertEqual(set(data["generated"]), {"mul_inplace"})
            self.assertIn("eq_inplace", data["unavailable"])
            evidence = dict(device="cpu", torch=target["torch"], unavailable=data["unavailable"],
                            package=checksum(out), failed={}, failed_precision={}, qualified={"mul_inplace": {}},
                            library="f"*64)
            with self.assertRaisesRegex(ValueError, "missing verified runtime identity"):
                generate.certify(out, evidence)
            from qualification_fixture import verified_report
            evidence = verified_report(evidence)
            with self.assertRaisesRegex(ValueError, "missing observations"):
                generate.certify(out, evidence)
            (out / "boxed.h").write_text("")
            with self.assertRaisesRegex(ValueError, "differs"):
                generate.certify(out, evidence)

    def test_complex_pair_boundaries(self):
        from aten_additional import pairs
        targets = pairs.catalogue()
        spec, _, guards, body, _ = pairs.lower("fft_c2c_pairs", targets["fft_c2c_pairs"])
        self.assertEqual(spec["dtypes"], ["float32"])
        self.assertIn("push_complex", body)
        self.assertIn("check_complex", body)
        self.assertEqual(guards.count("expected real/imaginary pairs"), 2)
        _, suite, _, body, _ = pairs.lower("linalg_eig_pairs", targets["linalg_eig_pairs"])
        self.assertEqual(body.count("check_complex"), 2)
        self.assertEqual(suite["cases"][0]["out1"]["shape"], [2, 2, 2])

    def test_reference_callable_is_offline_only(self):
        from aten_additional import fixtures
        targets = fixtures.catalogue()
        for name in ("batch_norm_elemt", "conv_depthwise2d"):
            _, _, _, body, _ = fixtures.lower(name, targets[name])
            self.assertIn("op.callBoxed", body)
            self.assertNotIn("REFERENCES", body)

    def test_probe_restricts_only_observed_failures(self):
        from aten_additional.capabilities import mutation_profile
        from aten_additional import mutation
        from runner_codegen import canonical_case_hash
        from tempfile import TemporaryDirectory
        import json

        name = "clamp_max_inplace"
        schema = mutation.catalogue()[name]["schema"]
        _, suite, *_ = mutation.lower(name, schema)
        with TemporaryDirectory() as temp:
            p = Path(temp)
            (p / "suites/functional").mkdir(parents=True)
            (p / "suites/functional" / (name + ".json")).write_text(json.dumps(suite))
            manifest = {"device": "example", "torch": "2", "trial": True, "generated": {name: schema}}
            (p / "manifest.json").write_text(json.dumps(manifest))
            log = [json.dumps({"record": "run_manifest", "explicit_stream": True})]
            for c in suite["cases"]:
                cid = suite["contract"]
                status = ("expected_rejection" if c.get("expect_reject") else
                          "fail" if c["name"] == "dense_float64" else "pass")
                for entry in ("provider", "functional_default"):
                    log.append(json.dumps(dict(case=cid + "/" + c["name"], status=status, entry=entry,
                                               provider="aten." + cid if entry == "provider" else "policy_default",
                                               device="example", case_hash=canonical_case_hash(cid, c),
                                               build_expected_sdk={"sha256": "a"*64}, reason="golden mismatch")))
            report = mutation_profile(p, log, "a"*64)
            self.assertEqual(report["blocked"], {schema: ["float64"]})
            unsupported = [line.replace("golden mismatch", "not implemented for double") for line in log]
            self.assertEqual(mutation_profile(p, unsupported, "a"*64), report)
            for reason in ("out of memory", "not implemented for float"):
                with self.assertRaises(ValueError):
                    mutation_profile(p, [line.replace("golden mismatch", reason) for line in log], "a"*64)
            for bad in (log[:-1], log + [log[-1]], log[1:]):
                with self.assertRaises(ValueError):
                    mutation_profile(p, bad, "a"*64)
            with self.assertRaises(ValueError):
                mutation_profile(p, log, "b"*64)
            spec, restricted, header, *_ = mutation.lower(name, schema, blocked=["float64"])
            self.assertNotIn("float64", spec["dtypes"])
            self.assertEqual(restricted["rejected_dtypes"], ["float64"])
            self.assertNotIn("kFloat64", header)
            self.assertIn("kFloat32", header)
            for c in restricted["cases"]:
                if c["self"]["dtype"] == "float64":
                    self.assertEqual(c["expect_reject"], "contract")
                    self.assertEqual(c["self"]["values"], c["self"]["expected"])

    def test_preserve_empty_results(self):
        from aten_additional import remaining
        with self.assertRaisesRegex(ValueError, "unreviewed"):
            remaining.catalogue(empty_outputs=("unknown.out0",))
        targets = remaining.catalogue(empty_outputs=("log_sigmoid_forward.out1",))
        _, cases, _, _, _ = remaining.lower("linalg_lstsq", targets["linalg_lstsq"])
        for i in [1, 2, 3]:
            self.assertEqual(cases["cases"][0][f"out{i}"]["shape"], [0])
        _, cases, _, _, _ = remaining.lower("log_sigmoid_forward", targets["log_sigmoid_forward"])
        self.assertEqual(cases["cases"][0]["out1"]["expected"], [])

    def test_sections_are_disjoint(self):
        from aten_additional import mutation, fixtures, pairs, remaining
        new = remaining.catalogue()
        self.assertFalse(new.keys() & (mutation.catalogue().keys() |
                                      fixtures.catalogue().keys() | pairs.catalogue().keys()))
        for name, guard in (("coo_rows_to_offsets", "sorted_in_range"), ("offsets_to_coo", "segments")):
            body = remaining.lower(name, new[name])[3]
            self.assertLess(body.index("indices::" + guard), body.index("op.callBoxed"))

    def test_privateuse_requires_direct_registration(self):
        import torch
        from aten_additional import generate
        with TemporaryDirectory() as root:
            out = Path(root) / "private"
            target = dict(torch=torch.__version__, device="ascend", registrations={
                str(torch.ops.aten.mul_.Tensor._schema): ["CompositeImplicitAutograd"]})
            generate.generate(out, target)
            self.assertFalse(json.loads((out / "manifest.json").read_text())["generated"])


if __name__ == "__main__":
    unittest.main()
