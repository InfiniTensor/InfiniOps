"""Check generated contracts, inputs and independent deterministic oracles."""
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from aten_routing import generate
from runner_codegen import canonical_case_hash


class RoutingContracts(unittest.TestCase):
    def test_generated_contracts_and_rejections(self):
        with TemporaryDirectory() as tmp:
            dst = Path(tmp) / "package"
            with self.assertRaises(ValueError):
                generate.generate(dst, {"device": "cpu", "torch": ""})
            generate.generate(dst, {"device": "cpu", "torch": "example"})
            manifest = json.loads((dst / "manifest.json").read_text())
            self.assertTrue(manifest["trial"])
            self.assertEqual(len(manifest["generated"]), len(list(generate.definitions())))
            for path in sorted((dst / "contracts/functional").glob("*.json")):
                spec = json.loads(path.read_text())
                suite = json.loads((dst / "suites/functional" / path.name).read_text())
                self.assertEqual(suite["contract"], f"{spec['id']}@1:Tensor.out")
                outputs = {item["write"] for item in spec["signature"] if "write" in item}
                self.assertTrue(outputs)
                self.assertTrue(any("expect_reject" not in c for c in suite["cases"]))
                self.assertTrue(any("expect_reject" in c for c in suite["cases"]))
                identities = set()
                for case in suite["cases"]:
                    identities.add(canonical_case_hash(suite["contract"], case))
                    for key in outputs:
                        if case[key] is not None and "expect_reject" in case:
                            self.assertEqual(case[key]["values"], case[key]["expected"])
                self.assertEqual(len(identities), len(suite["cases"]))

    def test_promotion_requires_matching_target_and_complete_evidence(self):
        from aten_pack.qualify import checksum
        with TemporaryDirectory() as tmp:
            dst = Path(tmp) / "package"
            target = {"device": "cpu", "torch": "example"}
            generate.generate(dst, target)
            evidence = dict(target, library="a"*64, failed={}, failed_precision={},
                            package=checksum(dst), qualified={}, unavailable={})
            with self.assertRaises(ValueError):
                generate.certify(dst, evidence)
            for path in (dst / "suites/functional").glob("*.json"):
                suite = json.loads(path.read_text())
                cases = {suite["contract"] + "/" + c["name"]: [1., 1., 1.]
                         for c in suite["cases"] if not c.get("expect_reject")}
                evidence["qualified"][path.stem] = dict(cases=cases)
            from qualification_fixture import runner_report
            with self.assertRaisesRegex(ValueError, "runtime identity"):
                generate.certify(dst, evidence)
            evidence = runner_report(dst, evidence['library'])
            for change in (dict(torch="other"), dict(package="0"*64),
                           dict(failed_precision={"op": "dtype"})):
                with self.assertRaises(ValueError):
                    generate.certify(dst, dict(evidence, **change))
            generate.certify(dst, evidence)
            self.assertFalse(json.loads((dst/"manifest.json").read_text())["trial"])

    def test_distribution_boundaries(self):
        for c in generate.sample_cases():
            if "expect_reject" in c:
                continue
            v = c["attributes"]
            x = c["logits"]["values"]
            indices = sorted(range(len(x)), key=x.__getitem__, reverse=True)
            idx = indices[0]
            if v["temperature"]:
                weights = [math.exp((x[i]-max(x))/v["temperature"]) for i in indices]
                threshold = v["uniform"] * min(sum(weights)*v["top_p"], sum(weights[:v["top_k"]]))
                for i, weight in zip(indices, weights):
                    threshold -= weight
                    if threshold <= 0:
                        idx = i
                        break
            self.assertEqual(c["out"]["expected"], [idx])

    def test_optional_cuda_keeps_the_same_public_contract_and_cases(self):
        with TemporaryDirectory() as tmp:
            roots = [Path(tmp) / d for d in ("cpu", "nvidia")]
            for root in roots:
                generate.generate(root, {"device": root.name, "torch": "example"})
            self.assertFalse((roots[0] / "cuda").exists())
            self.assertTrue((roots[1] / "cuda/index_max.cu").is_file())
            for part in ("contracts", "suites"):
                path = Path(part) / "functional/sample_from_uniform.json"
                self.assertEqual((roots[0] / path).read_bytes(), (roots[1] / path).read_bytes())

    def test_route_inverse(self):
        for c in generate.plan_cases():
            if "expect_reject" in c:
                continue
            for pos, group in enumerate(c["ids"]["values"]):
                slot = c["scatter"]["expected"][pos]
                offsets = c["offsets"]["expected"]
                if group >= 0:
                    self.assertTrue(offsets[group] <= slot < offsets[group+1])
                    self.assertEqual(c["gather"]["expected"][slot], pos // c["ids"]["shape"][1])
                else:
                    self.assertEqual(slot, offsets[-1])


if __name__ == "__main__":
    unittest.main()
