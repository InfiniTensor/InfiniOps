import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import qualify_metax_lm_dense_performance as collector
import verify_metax_lm_dense_aa as verifier


class MetaXPerformanceAdmissionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.archive = root / "aa"
        self.archive.mkdir()
        self.output = root / "ab"
        self.receipt = root / "launch.json"
        self.plan = {
            "protocol": {"baseline_artifact": "baseline", "candidate_artifact": "candidate"},
            "old_libraries": {"libinfiniops.so": "old", "libinfinirt.so": "rt", "libinfiniccl.so": "ccl"},
            "candidate_libraries": {"libinfiniops.so": "new", "libinfinirt.so": "rt", "libinfiniccl.so": "ccl"},
        }
        self.write(self.archive / "plan.json", self.plan)
        self.write(self.receipt, {"controller_sha256": collector.sha256(collector.__file__)})
        self.result = self.archive / "calibration-result.json"
        self.write(self.result, {"status": "PASS"})
        self.reference = [{"steps": [1, 2]}]
        self.write(self.archive / "correctness-reference.json", self.reference)
        self.exit_status = self.archive / "exit-status"
        self.exit_status.write_text("0")

    @staticmethod
    def write(path, value):
        path.write_text(json.dumps(value))

    def admit(self, result_hash=None):
        return collector.admit_ab(
            self.plan, self.output, self.archive, self.receipt,
            collector.sha256(self.receipt), result_hash or collector.sha256(self.result),
        )

    @patch("verify_metax_lm_dense_aa.verify_calibration")
    def test_failed_aa_never_reaches_candidate_or_audit(self, verify):
        self.exit_status.write_text("2")
        with self.assertRaisesRegex(RuntimeError, "passing A/A"):
            self.admit()
        verify.assert_not_called()

    @patch("verify_metax_lm_dense_aa.verify_calibration")
    def test_result_hash_and_candidate_identity_are_frozen(self, verify):
        with self.assertRaisesRegex(RuntimeError, "result bytes"):
            self.admit("0" * 64)
        self.plan["protocol"]["candidate_artifact"] = "another"
        with self.assertRaisesRegex(RuntimeError, "plan differs"):
            self.admit()
        verify.assert_not_called()

    @patch("verify_metax_lm_dense_aa.verify_calibration")
    def test_audit_then_checks_shared_runtime_and_uses_original_reference(self, verify):
        result = {"status": "PASS", "frozen_protocol": {}}
        verify.return_value = result
        self.assertEqual(self.admit(), (result, self.reference))
        verify.assert_called_once()
        self.plan["candidate_libraries"]["libinfinirt.so"] = "different"
        self.write(self.archive / "plan.json", self.plan)
        with self.assertRaisesRegex(RuntimeError, "libinfinirt"):
            self.admit()

    def test_evaluation_collects_the_two_frozen_wheels_as_distinct_arms(self):
        self.output.mkdir()
        frozen = {"frozen_protocol": {"closed": True}, "protocol_fingerprint": "fingerprint"}
        old, new = self.output / "old.whl", self.output / "new.whl"
        old.write_bytes(b"old")
        new.write_bytes(b"new")
        stats, lock = self.output / "performance.py", self.output / "model.lock"
        stats.write_text("# fixture")
        lock.write_text("fixtures")
        self.plan.update(
            pci_bdf="0000:3b:00.0", cpu_affinity="36-39", device_local_cpus="36-39",
            gpu=6, source_hashes={}, wheels={p.name: collector.sha256(p) for p in (old, new)},
            statistics_sha256=collector.sha256(stats), model_lock=lock.name,
            model_lock_sha256=collector.sha256(lock), python_paths=[], native_paths=[],
            sessions=1, pairs_per_session=1, inter_session_seconds=0,
        )
        self.plan["protocol"].update(
            baseline_artifact=collector.sha256(old), candidate_artifact=collector.sha256(new),
            metrics={"decode_ns": {"direction": "lower", "class": "stable"}},
        )
        reported = {}
        def assess(document):
            reported.update(document)
            return {"status": "PASS"}

        read_text = Path.read_text
        def read_local_cpu_or_file(path, *args, **kwargs):
            if path.name == "local_cpulist":
                return "36-39\n"
            return read_text(path, *args, **kwargs)

        with (
            patch.object(Path, "read_text", read_local_cpu_or_file),
            patch.object(collector.runpy, "run_path", return_value={"assess": assess}),
            patch.object(collector.subprocess, "run") as child,
            patch.object(collector, "snapshot"),
            patch.object(collector, "arm", side_effect=[
                ({"decode_ns": 100}, self.reference),
                ({"decode_ns": 99}, self.reference),
            ]) as arm,
        ):
            self.assertEqual(
                collector.collect(self.plan, self.output, self.output, frozen, self.reference), 0
            )

        installs = [call.args[0][-1] for call in child.call_args_list
                    if call.args[0][1:3] == ["-m", "pip"]]
        self.assertEqual(installs, [str(old), str(new)])
        self.assertIs(arm.call_args_list[0].args[-1], self.plan["old_libraries"])
        self.assertIs(arm.call_args_list[1].args[-1], self.plan["candidate_libraries"])
        self.assertEqual(reported["phase"], "evaluate")
        self.assertEqual(reported["protocol_fingerprint"], "fingerprint")
        self.assertEqual(reported["samples"]["decode_ns"][0]["run_id"], "ab-s01-p01")

    def test_independent_evaluation_rebuilds_pairs_and_checks_candidate_identity(self):
        self.output.mkdir()
        stats = self.output / "performance.py"
        stats.write_text(
            "def _fingerprint(protocol):\n"
            "    assert protocol == {'epsilon': 0.01}\n"
            "    return 'fingerprint'\n"
            "def assess(document):\n"
            "    if document['phase'] == 'calibrate':\n"
            "        return {'status': 'PASS', 'protocol_fingerprint': 'local-fingerprint',\n"
            "                'frozen_protocol': {'epsilon': 0.01000000000000005}}\n"
            "    assert document['protocol_fingerprint'] == 'local-fingerprint'\n"
            "    return {'status': 'PASS', 'protocol_fingerprint': 'local-fingerprint'}\n"
        )
        controller = self.output / "controller.py"
        controller.write_text("# frozen collector fixture\n")
        self.plan.update(
            gpu=6, pci_bdf="0000:3b:00.0", device_policy=["locked-driver"],
            dtype="bfloat16", model_manifest_sha256="manifest", model_lock_sha256="lock",
            workload=[17, 1, 16], warmups=1, timed_requests=2,
            sessions=1, pairs_per_session=1, worker_cpu_list=[36, 37, 38, 39],
            statistics_sha256=collector.sha256(stats),
        )
        self.plan["protocol"]["metrics"] = {"decode_ns": {"direction": "lower", "class": "stable"}}
        self.write(self.archive / "plan.json", self.plan)
        self.write(self.output / "plan.json", self.plan)
        self.write(self.receipt, {"protocol_sha256": collector.sha256(self.archive / "plan.json"),
                                  "controller_sha256": collector.sha256(controller)})
        calibration = {"status": "PASS", "protocol_fingerprint": "fingerprint",
                       "frozen_protocol": {"epsilon": 0.01}}
        self.write(self.result, calibration)
        self.write(self.archive / "calibration.json", {"phase": "calibrate"})
        self.write(self.output / "aa-admission.json", {
            "protocol_fingerprint": "fingerprint", "launch_receipt_sha256": collector.sha256(self.receipt),
            "calibration_result_sha256": collector.sha256(self.result),
        })
        self.write(self.output / "correctness-reference.json", self.reference)
        sid, run_id = "ab-s01", "ab-s01-p01"
        (self.output / "controller.log").write_text(
            f"2026-11-22T00:00:00+00:00 START {sid}\n2026-11-22T00:02:00+00:00 COMPLETE {run_id}\n"
        )
        (self.output / f"{sid}-clocks.log").write_text("0000:3b:00.0 XCORE\n")
        (self.output / f"{sid}-power.log").write_text("0000:3b:00.0\n  mode : Normal\n")

        def write_worker(role, library_key, decode_ns):
            report = {
                "status": "PUBLISHED_REQUESTS_COMPLETED", "device": "metax", "gpu": 6,
                "graph_requested": False, "model_dtype": "bfloat16",
                "libraries": self.plan[library_key], "model_manifest": "manifest",
                "model_lock_sha256": "lock", "requests": self.reference, "latency_screen": [{
                    "prompt_length": 17, "batch": 1, "decode_steps": 16, "samples": [
                        {"warmup": warmup, "decode_ns": decode_ns, "prefill_ns": 11,
                         "request_ns": 11 + decode_ns} for warmup in (True, False, False)
                    ],
                }],
            }
            label = f"{run_id}-{role}"
            (self.output / f"{label}.worker.log").write_text(
                "WORKER_CPU_AFFINITY [36, 37, 38, 39]\n" + json.dumps(report) + "\n"
            )
            for phase in ("idle-first", "idle-second", "released"):
                (self.output / f"{label}-{phase}.smi.log").write_text(
                    "locked-driver\n| 6 | C500 | 0000:3b:00.0 | 0% Disabled |\nno process found\n"
                )

        write_worker("left", "old_libraries", 100)
        write_worker("right", "candidate_libraries", 90)
        self.write(self.output / f"{run_id}.pair.json", {
            "run_id": run_id, "session": sid, "order": ["left", "right"],
            "medians_ns": {"left": {"decode_ns": 100}, "right": {"decode_ns": 90}},
        })
        self.write(self.output / "evaluation.json", {
            "schema_version": 1, "phase": "evaluate", "frozen_protocol": {"epsilon": 0.01},
            "protocol_fingerprint": "fingerprint", "baseline_artifact": "baseline",
            "candidate_artifact": "candidate", "samples": {"decode_ns": [{
                "run_id": run_id, "baseline_session": sid, "candidate_session": sid,
                "baseline": 100, "candidate": 90,
            }]},
        })
        result = self.output / "evaluation-result.json"
        verdict = {"status": "PASS", "protocol_fingerprint": "fingerprint"}
        self.write(result, verdict)
        args = (self.archive, self.output, self.receipt, calibration, 0)
        self.assertEqual(verifier.verify_evaluation(*args), verdict)

        self.write(result, {"status": "INCONCLUSIVE"})
        with self.assertRaisesRegex(ValueError, "Evaluation verdict mismatch"):
            verifier.verify_evaluation(*args)
        self.write(result, verdict)
        write_worker("right", "old_libraries", 90)
        with self.assertRaisesRegex(ValueError, "provenance or correctness mismatch"):
            verifier.verify_evaluation(*args)


if __name__ == "__main__":
    unittest.main()
