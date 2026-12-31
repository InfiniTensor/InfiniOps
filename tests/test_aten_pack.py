"""Acceptance criteria for generated functional providers (no GPU required)."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from aten_pack.qualify import (_observations, certify, checksum, evaluate, joint_log,
                               verify_certified, verify_screen)
from qualification_fixture import runner_log, verified_report
from runner_codegen import canonical_case_hash


class Qualification(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "manifest.json").write_text(json.dumps({"trial": True, "device": "ascend", "torch": "test",
                                                           "generated": {"demo": "aten::demo(Tensor self) -> Tensor"}, "unavailable": {}}))
        folder = self.root / "suites/functional"
        folder.mkdir(parents=True)
        contract = "infini.demo@1:Tensor.out"
        cases = [{"name": "ok"}, {"name": "bad", "expect_reject": "contract"}]
        (folder / "demo.json").write_text(json.dumps(dict(contract=contract, cases=cases)))
        self.rows = [dict(record="run_manifest", explicit_stream=True)]
        for case, status in zip(cases, ("pass", "expected_rejection")):
            for entry in ("provider", "functional_default"):
                self.rows.append(dict(status=status, entry=entry, device="ascend",
                                      case=contract + "/" + case["name"],
                                      case_hash=canonical_case_hash(contract, case),
                                      provider="aten." + contract, build_expected_sdk={"sha256": "lib"},
                                      synchronized_call_us=[3., 1., 2.]))

        self.identity = verified_report(dict(device="ascend", torch="test", library="a"*64,
                                             package=checksum(self.root)))["runs"][0]

    def release(self, rows, *, wrap=False):
        rows = copy.deepcopy(rows)
        for r in rows:
            if "build_expected_sdk" in r:
                r["build_expected_sdk"].update(sha256="a"*64, runner_sha256="d"*64)
        lines = ["INFINIOPS_VERIFIED " + json.dumps(self.identity), *map(json.dumps, rows)]
        if wrap:
            lines = joint_log(lines, "ascend", "a"*64)
        return evaluate(self.root, lines, "ascend", "a"*64, "test")

    def check(self, rows):
        return _observations(self.root, map(json.dumps, rows), "ascend", "lib", "test")

    def complete_run(self):
        rows = copy.deepcopy(self.rows)
        cases = {r["case"]: r["case_hash"] for r in rows[1:]}
        rows[0].update(required_selected=[dict(case=k, case_hash=v, public_required=True) for k, v in cases.items()],
                       selected_cases=2, required_selected_cases=2)
        for r in rows[1:]:
            if r["entry"] == "functional_default":
                r.update(provider="policy_default", synchronized_functional_us=[4., 3., 1.])
        rows.append(dict(rows[1], provider="other.valid"))
        rows.append(dict(record="run_summary", status="development_pass", selected_cases=2,
                         executed_invocations=3, expected_rejections=2, public_invocations=2, unsupported_cases=0))
        return rows

    def test_release_binds_tested_package_and_loaded_client(self):
        rows = self.complete_run()
        report = self.release(rows)
        self.assertIn("demo", report["qualified"])
        for wrap in (False, True):
            for key in ("runner", "library", "torch", "device"):
                before = self.identity[key]
                self.identity[key] = "c" * 64
                with self.assertRaises(ValueError):
                    self.release(rows, wrap=wrap)
                self.identity[key] = before
            with self.assertRaises(ValueError):
                self.release(rows[:-1], wrap=wrap)
            partial = copy.deepcopy(rows)
            del partial[2]["synchronized_functional_us"]
            with self.assertRaises(ValueError):
                self.release(partial, wrap=wrap)
            with self.assertRaises(ValueError):
                self.release(rows[:1] + rows[2:], wrap=wrap)
            changed = self.root / "source.cc"
            changed.write_text("throw 1;")
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                self.release(rows, wrap=wrap)
            with self.assertRaises(ValueError):
                certify(self.root, report)
            changed.unlink()
        with self.assertRaisesRegex(ValueError, "runtime verification"):
            evaluate(self.root, map(json.dumps, rows), "ascend", "a"*64, "test")
        certify(self.root, report)
        self.assertFalse(json.loads((self.root / "manifest.json").read_text())["trial"])

    def test_split_suite_requires_two_complete_clients(self):
        runs = []
        for index in (1, 3):
            rows = self.complete_run()
            manifest, summary = rows[0], rows[-1]
            pair = rows[index:index+2]
            manifest.update(selected_cases=1, required_selected_cases=1,
                            required_selected=[manifest["required_selected"][index // 2]])
            summary.update(selected_cases=1, public_invocations=1, executed_invocations=2 if index == 1 else 0,
                           expected_rejections=0 if index == 1 else 2)
            identity = dict(self.identity, runner=str(index)*64)
            for row in pair:
                row["build_expected_sdk"].update(sha256=identity["library"], runner_sha256=identity["runner"])
            runs.append(["INFINIOPS_VERIFIED " + json.dumps(identity),
                         *map(json.dumps, [manifest, *pair, summary])])
        report = evaluate(self.root, runs[0], "ascend", "a"*64, "test", additional=runs[1:])
        self.assertEqual(len(report["runs"]), 2)
        self.assertIn("demo", report["qualified"])
        runs[1].pop()
        with self.assertRaisesRegex(ValueError, "incomplete joint run"):
            evaluate(self.root, runs[0], "ascend", "a"*64, "test", additional=runs[1:])

    def test_joint_provider_isolation(self):
        rows = self.complete_run()

        def check(data):
            return self.release(data, wrap=True)

        self.assertIn("demo", check(rows)["qualified"])
        early_reject = copy.deepcopy(rows)
        early_reject[4]["provider"] = ""
        self.assertIn("demo", check(early_reject)["qualified"])
        alternate = copy.deepcopy(rows)
        alternate[1]["provider"] = "another.valid"
        self.assertIn("demo", check(alternate)["failed"])
        for i, change in [(-1, {"executed_invocations": 2}), (-2, {"status": "failed"}),
                          (-2, {"case_hash": "other"}), (-2, {"provider": rows[1]["provider"]}),
                          (2, {"synchronized_functional_us": []})]:
            bad = copy.deepcopy(rows)
            bad[i].update(change)
            with self.assertRaises(ValueError):
                check(bad)
        with self.assertRaises(ValueError):
            check(rows[:-1])

    def test_diagnostics_cover_full_transcript(self):
        log = runner_log(self.root, "a"*64)

        def check(lines):
            return evaluate(self.root, lines, "ascend", "a"*64, "test")

        for warning in (["Warning: aten::demo CPU_fallback"],
                        ["Warning: aten::demo CPU-FALLBACK"],
                        ["Warning: aten::demo falls back", " to CPU."],
                        ["Warning: aten::demo ", " falling back to CPU."],
                        [json.dumps(dict(record="warning", symbol="aten::demo", code="cpu_fallback"))]):
            for position in (0, 1, 2, len(log)):
                with self.subTest(warning=warning, position=position):
                    evidence = check(log[:position] + warning + log[position:])
                    self.assertIn("demo", evidence["failed"])
                    with self.assertRaises(ValueError):
                        certify(self.root, evidence)
        for warning in ("Warning: Casting input of dtype float64 to float32",
                        "Warning: cpu_fallback",
                        "Warning: aten::other falling back to CPU",
                        "Warning: aten::other: an autograd kernel was not registered"):
            with self.assertRaises(ValueError):
                check([warning] + log)
        self.assertFalse(check(["registered aten::_grid_sampler_2d_cpu_fallback"] + log)["failed"])

    def test_runtime_is_bound_to_pinned_inputs(self):
        for missing in ("runtime", "pinned", "different"):
            data = copy.deepcopy(self.identity)
            if missing == "runtime":
                del data["runtime"]
            elif missing == "pinned":
                del data["inputs"]["runtime"]
            else:
                data["runtime"] = "e"*64
            log = runner_log(self.root, "a"*64)
            log[0] = "INFINIOPS_VERIFIED " + json.dumps(data)
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                evaluate(self.root, log, "ascend", "a"*64, "test")

    def test_joint_coverage_counts_before_promotion(self):
        log = runner_log(self.root, "a"*64)
        for index, field, valid in ((1, "selected_contracts", 1),
                                    (-1, "verified_contract_providers", 1),
                                    (-1, "dtype_cases_passed", 0),
                                    (-1, "dtype_cases_unqualified", 0)):
            for value in (-1, 1 - valid, 3, bool(valid), float(valid), str(valid), None):
                bad = log.copy()
                bad[index] = json.dumps(dict(json.loads(log[index]), **{field: value}))
                with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, field):
                    evaluate(self.root, bad, "ascend", "a"*64, "test")
            log[index] = json.dumps(dict(json.loads(log[index]), **{field: valid}))
        certify(self.root, evaluate(self.root, log, "ascend", "a"*64, "test"))

    def test_joint_counts_distinguish_domains_and_dtype_probes(self):
        rows = self.complete_run()
        summary = rows.pop()
        manifest = rows[0]
        # One domain and one probe have dtype_ names. A second provider
        # supplies the only fixture_kind labels in a real transcript.
        contract = "infini.extra@1:Tensor.out/"
        domain = dict(rows[1], case=contract + "dtype_float32_to_half_x", provider="specialist")
        probe = dict(rows[1], case=contract + "dtype_float32_to_half_y", provider="probe_only")
        miss = dict(probe, status="not_qualified", phase="qualification", provider="unavailable",
                    fixture_kind="dtype_probe")
        rows.extend([domain, dict(miss, case=domain["case"], fixture_kind="domain"),
                     probe, dict(probe, provider="specialist"), miss, dict(miss, case=contract + "dtype_z")])
        manifest.update(selected_contracts=2, selected_cases=5)
        summary.update(selected_cases=5, executed_invocations=6, verified_contract_providers=3,
                       dtype_cases_passed=1, dtype_cases_unqualified=1)

        def check(**changes):
            lines = list(map(json.dumps, [*rows, dict(summary, **changes)]))
            self.assertEqual(list(joint_log(lines, "ascend", "lib")), lines)

        check()
        for field, value in (("verified_contract_providers", 4), ("verified_contract_providers", 2),
                             ("dtype_cases_passed", 0), ("dtype_cases_passed", 2),
                             ("dtype_cases_unqualified", 0)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                check(**{field: value})
        # Remove the two partial misses. Successful rows alone do not
        # identify which dtype_ case was authored and which was generated.
        rows.remove(miss)
        rows.remove(dict(miss, case=domain["case"], fixture_kind="domain"))
        check()
        manifest["required_selected"].append(dict(case=probe["case"], case_hash=probe["case_hash"]))
        manifest["required_selected_cases"] += 1
        check(verified_contract_providers=4)
        with self.assertRaisesRegex(ValueError, "verified_contract_providers"):
            check()

    def test_certification_replays_all_observations_and_counts(self):
        report = self.release(self.complete_run())
        for change in (dict(median_us=-1), dict(samples_us=[]), dict(median_us=3)):
            altered = copy.deepcopy(report)
            altered["qualified"]["demo"].update(change)
            with self.assertRaisesRegex(ValueError, "replay"):
                certify(self.root, altered)
        altered = copy.deepcopy(report)
        cases = altered["qualified"]["demo"]["cases"]
        cases[next(iter(cases))] = []
        with self.assertRaisesRegex(ValueError, "replay"):
            certify(self.root, altered)
        with self.assertRaisesRegex(ValueError, "transcripts"):
            certify(self.root, dict(report, transcripts=[]))
        report["transcripts"][0]["text"] += "Warning: cpu_fallback"
        with self.assertRaisesRegex(ValueError, "transcript mismatch"):
            certify(self.root, report)
        self.assertTrue(json.loads((self.root / "manifest.json").read_text())["trial"])

    def test_shared_archive_and_stale_source(self):
        log = runner_log(self.root, "a"*64)
        with tempfile.TemporaryDirectory() as archive:
            for _ in range(2):
                report = evaluate(self.root, log, "ascend", "a"*64, "test", archive=archive)
            original, = Path(archive).glob("*.log")
            saved = original.read_bytes()
            original.write_text("partial")
            with self.assertRaisesRegex(ValueError, "transcript mismatch"):
                certify(self.root, report)
            original.write_bytes(saved)
            certify(self.root, json.loads(json.dumps(report)))
            manifest = json.loads((self.root / "manifest.json").read_text())
            verify_certified(self.root, manifest)
            (self.root / "source.cc").write_text("changed")
            with self.assertRaisesRegex(ValueError, "unchanged qualified"):
                verify_certified(self.root, manifest)

    def test_screen_only_and_terminal_failure(self):
        def screen(lines):
            return evaluate(self.root, lines, "ascend", "a"*64, "test", screen=True)
        clean = runner_log(self.root, "a"*64)
        candidate = screen(clean)
        verify_screen(self.root, candidate)
        with self.assertRaisesRegex(ValueError, "screening cannot promote"):
            certify(self.root, candidate)
        trial = runner_log(self.root, "a"*64, {"infini.demo@1:Tensor.out/ok": "result mismatch"})
        with self.assertRaisesRegex(ValueError, "failed joint observation"):
            evaluate(self.root, trial, "ascend", "a"*64, "test")
        for invalid in (trial[:-1], trial[:-1] + [clean[-1]], trial + [trial[-1]], trial + [trial[2]]):
            with self.assertRaises(ValueError):
                screen(invalid)
        failed = screen(trial)
        self.assertEqual(failed["screen_findings"][0]["phase"], "invocation")
        self.assertEqual(failed["failed"]["demo"], "result mismatch")
        trial[3] = json.dumps(dict(json.loads(trial[3]), status="not_qualified", phase="qualification"))
        trial[-1] = "INCOMPLETE executed=1 unsupported=0 unexecuted=0 missing_providers=0"
        refused = screen(trial)
        self.assertEqual(refused["screen_findings"][0]["phase"], "qualification")
        with self.assertRaises(ValueError):
            evaluate(self.root, trial, "ascend", "a"*64, "test")

    def test_all_paths_required(self):
        result = self.check(self.rows)
        self.assertEqual(result["qualified"]["demo"]["median_us"], 2.)
        for i in range(1, len(self.rows)):
            self.assertIn("demo", self.check(self.rows[:i] + self.rows[i + 1:])["failed"])

    def test_incorrect_identities(self):
        for field, value in (("device", "cpu"), ("provider", "portable"),
                             ("case_hash", ""), ("build_expected_sdk", {"sha256": "other"})):
            rows = copy.deepcopy(self.rows)
            rows[1][field] = value
            with self.assertRaises(ValueError):
                self.check(rows)
        self.rows[0]["explicit_stream"] = False
        with self.assertRaises(ValueError):
            self.check(self.rows)

    def test_target_identity(self):
        for device, sdk in [("cpu", "test"), ("ascend", "other")]:
            with self.assertRaisesRegex(ValueError, "target"):
                _observations(self.root, map(json.dumps, self.rows), device, "lib", sdk)

    def test_precision_is_independent(self):
        manifest = self.root / "manifest.json"
        data = json.loads(manifest.read_text())
        data["precision"] = {"demo": {"float16": "added"}}
        manifest.write_text(json.dumps(data))
        path = self.root / "suites/functional/demo.json"
        suite = json.loads(path.read_text())
        extra = {"name": "dense_float16"}
        suite["cases"].append(extra)
        path.write_text(json.dumps(suite))
        for original in self.rows[1:3]:
            result = self.check(self.rows)
            self.assertIn("demo", result["qualified"])
            self.assertIn("float16", result["failed_precision"]["demo"])
            self.rows.append(dict(original, case=suite["contract"] + "/dense_float16",
                                  case_hash=canonical_case_hash(suite["contract"], extra)))
        result = self.check(self.rows)
        self.assertFalse(result["failed_precision"])
        self.assertEqual(len(result["qualified"]["demo"]["cases"]), 2)
        self.rows[-1]["status"] = "failed"
        result = self.check(self.rows)
        self.assertIn("demo", result["qualified"])
        self.assertIn("float16", result["failed_precision"]["demo"])

    def test_missing_nested_autograd(self):
        manifest = self.root / "manifest.json"
        data = json.loads(manifest.read_text())
        data["vjp"] = ["demo"]
        manifest.write_text(json.dumps(data))
        lines = list(map(json.dumps, self.rows))
        lines.append("Warning: npu::npu_format_cast: an autograd kernel was not registered")
        with self.assertRaisesRegex(ValueError, "unattributed missing autograd"):
            _observations(self.root, lines, "ascend", "lib", "test")
        result = _observations(self.root, lines, "ascend", "lib", "test", {"npu::npu_format_cast": ["demo"]})
        self.assertIn("missing autograd kernel", result["failed"]["demo"])

    def test_warning_overrides_numeric_success(self):
        log = [json.dumps(row) for row in self.rows]
        log.append("Warning: aten::demo will fallback to run on the CPU")
        result = _observations(self.root, log, "ascend", "lib", "test")
        self.assertIn("demo", result["failed"])
        log.append("Warning: unknown operation falling back to CPU")
        with self.assertRaises(ValueError):
            _observations(self.root, log, "ascend", "lib", "test")

    def test_unsupported_is_not_a_pass(self):
        self.rows[1].pop("entry")
        self.rows[1].update(status="not_qualified", reason="unsupported")
        self.assertEqual(self.check(self.rows)["failed"]["demo"], "unsupported")

    def test_no_silent_retry(self):
        with self.assertRaises(ValueError):
            self.check(self.rows + [self.rows[1]])
        for times in ([], [1, 2], [0, 1, 2], [1, float("nan"), 2]):
            self.rows[1]["synchronized_call_us"] = times
            self.assertIn("demo", self.check(self.rows)["failed"])


if __name__ == "__main__":
    unittest.main()
