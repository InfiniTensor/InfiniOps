import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    import torch
except ImportError:
    torch = None
if torch is not None:
    from aten_state_pack import generate as state
    from aten_state_pack.select_profiles import narrow
    from aten_state_pack.probe_storage import bits, mismatches, probe, sentinels
    from qualification_fixture import runner_log


@unittest.skipIf(torch is None, "requires the reference PyTorch SDK")
class StateProjection(unittest.TestCase):
    def test_no_cpu_or_composite_fallback(self):
        spec = state.catalogue()["adam_update"]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            state.generate(root, {"torch": "2.8", "device": "nvidia",
                                  "registrations": {spec["schema"]: ["CPU", "CompositeImplicitAutograd"]}})
            manifest = json.loads((root / "manifest.json").read_text())
            self.assertFalse(manifest["generated"])
            self.assertIn("adam_update", manifest["unavailable"])
            self.assertFalse((root / "provider-package.cmake").exists())

    def test_only_reviewed_immutable_projection(self):
        spec = state.catalogue()["adam_update"]
        spec["arguments"]["grads"] = "param"
        with self.assertRaises(ValueError):
            state.validate("adam_update", spec)

    def test_dtype_admission_uses_paired_evidence_and_preserves_fixtures(self):
        spec = state.catalogue()["adam_update"]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            trial, result, log = root/"trial", root/"selected", root/"trial.log"
            state.generate(trial, {"torch": "2.8", "device": "nvidia",
                                   "registrations": {spec["schema"]: ["CUDA"]}})
            suite_file = "suites/functional/adam_update.json"
            suite = json.loads((trial/suite_file).read_text())
            key = suite["contract"]
            sha = "a"*64
            fixture = runner_log(trial, sha)
            lines = list(map(json.loads, fixture[1:-1]))
            by_entry = {(row["case"], row["entry"]): row for row in lines[1:]}
            excluded = {("float64",)*4, ("float16", "float16", "float32", "float32")}
            expected = []
            failed = set()
            for sample in suite["cases"]:
                dtype = state.profile(spec, sample)
                rejected = sample.get("expect_reject")
                if rejected or dtype not in excluded:
                    expected.append(sample)
                for entry in ("provider", "functional_default"):
                    status = "expected_rejection" if rejected else "pass"
                    # A single failure of just one entry removes the entire tuple.
                    if not rejected and dtype in excluded and dtype not in failed:
                        if entry == ("provider" if dtype[0] == "float64" else "functional_default"):
                            status = "fail"
                            failed.add(dtype)
                    if status == "fail":
                        row = by_entry[key + "/" + sample["name"], entry]
                        row.update(status=status, phase="invocation", reason="profile failed")

            def save(rows):
                passed = sum(r.get("status") == "pass" for r in rows)
                footer = f"FAILED invocations=2 passed={passed} unsupported=0 unexecuted=0 missing_providers=0"
                log.write_text("\n".join(["CANONICAL 2.8 cuda:0 " + sha, fixture[0], *map(json.dumps, rows), footer]))

            save(lines)
            clean = log.read_text()
            for warning in ("Warning: CPU_fallback", "Warning: Casting input of dtype float64 to float32"):
                log.write_text(warning + "\n" + clean)
                with self.assertRaisesRegex(ValueError, "requires review"):
                    narrow(trial, log, root / "invalid")
            log.write_text(clean.replace(fixture[0], ""))
            with self.assertRaisesRegex(ValueError, "runtime verification"):
                narrow(trial, log, root / "invalid")
            save(lines)
            manifest = narrow(trial,log,result)
            self.assertTrue(manifest["trial"])
            self.assertEqual(set(manifest["failed_profiles"]["adam_update"]), excluded)
            restricted = json.loads((result/suite_file).read_text())
            self.assertEqual(restricted["cases"][:-1], expected)
            self.assertEqual(restricted["rejected_dtypes"], ["float64"])
            negative = restricted["cases"][-1]
            self.assertEqual(negative["expect_reject"], "contract")
            self.assertEqual(state.profile(spec, negative), ("float64",)*4)
            for key in spec["states"]:
                self.assertEqual(negative[key]["values"], negative[key]["expected"])
            path = "contracts/functional/adam_update.json"
            original = json.loads((trial/path).read_text())
            original["dtypes"].remove("float64")
            self.assertEqual(json.loads((result/path).read_text()), original)
            header = "include/state/adam_update.h"
            self.assertEqual((result/header).read_bytes(), (trial/header).read_bytes())
            source = (result/"providers/state.cc").read_text()
            self.assertIn("unqualified state tensor dtype combination", source)
            self.assertNotIn("kFloat64",source.split("static c10::List")[0])
            self.assertLess(source.index("accepts(a,v)"),source.index("findSchemaOrThrow"))
            record = dict(probe("cpu"), torch="2.8", device="cuda:0")
            sample = record["samples"]["bfloat16"]
            sample["observed"] = "0" * len(sample["expected"])
            storage = root / "storage.json"
            storage.write_text(json.dumps(record))
            smaller = narrow(trial, log, root / "smaller", storage=storage)
            self.assertEqual(smaller["storage_exclusions"], ["bfloat16"])
            self.assertTrue(excluded <= set(smaller["failed_profiles"]["adam_update"]))
            self.assertTrue(all("bfloat16" not in combo
                                for combo in smaller["allowed_profiles"]["adam_update"]))
            for rows in [lines[:-1], lines+[lines[-1]], [dict(lines[0],explicit_stream=False)]+lines[1:],
                         lines[:-1]+[dict(lines[-1],status="fail")],
                         lines[:-1]+[dict(lines[-1],case_hash="bad")],
                         lines[:-1]+[dict(lines[-1],build_expected_sdk=dict(sha256="0"*64))]]:
                save(rows)
                with self.assertRaises(ValueError):
                    narrow(trial,log,root/"invalid")
                self.assertFalse((root/"invalid").exists())

    def test_storage_probe(self):
        record = probe("cpu")
        sdk = record["torch"]
        self.assertFalse(mismatches(record, sdk, "cpu"))
        narrowed = sentinels(torch.float64).float().double()
        record["samples"]["float64"]["observed"] = bits(narrowed)
        self.assertEqual(mismatches(record, sdk, "cpu"), {"float64"})
        with self.assertRaises(ValueError):
            mismatches(record, sdk, "mlu:0")
        with self.assertRaises(ValueError):
            mismatches(record, sdk + ".other", "cpu")
        record["samples"]["float64"]["expected"] = bits(narrowed)
        with self.assertRaises(ValueError):
            mismatches(record, sdk, "cpu")
        del record["samples"]["float64"]
        with self.assertRaises(ValueError):
            mismatches(record, sdk, "cpu")

    def test_independent_optimizer(self):
        row = state.catalogue()["adam_update"]
        _, fn = state.validate("adam_update", row)
        for sample in state.cases(row, fn):
            if sample.get("expect_reject"):
                continue
            with self.subTest(case=sample["name"]):
                def tensor(key, field="values"):
                    x = sample[key]
                    data = torch.tensor(x[field], dtype=getattr(torch, x["dtype"]))
                    if "strides" in x:
                        return data.as_strided(x["shape"], x["strides"])
                    return data.reshape(x["shape"])

                attrs = sample["attributes"]
                dtype = torch.float64 if tensor("param").dtype == torch.float64 else torch.float32
                p = tensor("param").to(dtype)
                p.grad = tensor("grad").to(dtype)
                opt = torch.optim.Adam([p], lr=attrs["learning_rate"], eps=attrs["eps"],
                                       betas=(attrs["beta1"], attrs["beta2"]), foreach=False, fused=False)
                opt.state[p] = dict(step=torch.tensor(float(attrs["step"] - 1)),
                                    exp_avg=tensor("m").to(dtype), exp_avg_sq=tensor("v").to(dtype))
                opt.step()
                for key, result in zip(("param", "m", "v"), (p, opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"])):
                    want = tensor(key, "expected")
                    torch.testing.assert_close(result.to(want.dtype), want, rtol=1e-5, atol=sample[key]["atol"])


if __name__ == "__main__":
    unittest.main()
