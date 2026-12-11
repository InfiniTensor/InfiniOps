import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import run_metax_lm_http_campaign as campaign


class MetaXHttpCampaignTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        output = root / "results"
        output.mkdir()
        plan_path = root / "plan.json"
        self.plan = {
            "sessions": {"session-1": 1},
            "runtime": {"cpu_affinity": [4, 5]},
            "tools_sha256": {source: campaign.sha256_file(campaign.TOOLS.parent / source)
                             for source in campaign.REQUIRED_TOOLS},
        }
        campaign.write_json_new(plan_path, self.plan)
        self.args = SimpleNamespace(plan=plan_path, plan_sha256=campaign.sha256_file(plan_path), output=output)
        self.jobs = {role: {"python": role, "wheel": role} for role in ("baseline", "candidate")}
        self.workers = []
        self.calibration_args = []
        self.aa_status = "HTTP_CALIBRATION_READY"
        self.change_calibration_after_ab_starts = False

    def run_fake_process(self, command, log, timeout):
        if "--job" in command:
            job = campaign.read(Path(command[-1]))
            self.workers.append((job["formal_run"]["phase"], job["wheel"]))
            campaign.write_json_new(log.parent / "report.json", {"status": "HTTP_REQUESTS_RECORDED"})
            if job["formal_run"]["phase"] == "ab" and self.change_calibration_after_ab_starts:
                (self.args.output / "aa-qualification.json").write_text('{"status":"altered"}')
            return 0
        output = Path(command[command.index("--output") + 1])
        if output.name == "aa-qualification.json":
            campaign.write_json_new(output, {"status": self.aa_status})
            return int(self.aa_status != "HTTP_CALIBRATION_READY")
        self.calibration_args = command[command.index("--calibration") + 1:]
        campaign.write_json_new(output, {"status": "HTTP_PERFORMANCE_EVALUATED"})
        return 0

    def collect(self):
        with patch.object(campaign, "run_process", side_effect=self.run_fake_process):
            return campaign.collect(self.args, self.plan, self.jobs)

    def test_inconclusive_calibration_collects_only_old_wheel(self):
        self.aa_status = "HTTP_CALIBRATION_INSUFFICIENT"
        self.assertEqual(self.collect(), 1)
        self.assertEqual(self.workers, [("aa", "baseline")] * 4)
        self.assertFalse((self.args.output / "ab").exists())
        seal = campaign.read(self.args.output / "calibration-seal.json")
        self.assertEqual(seal["status"], self.aa_status)

    def test_successful_calibration_seals_before_abba(self):
        self.assertEqual(self.collect(), 0)
        self.assertEqual(self.workers, [("aa", "baseline")] * 4
                         + [("ab", role) for role in campaign.ORDER])
        seal = campaign.read(self.args.output / "calibration-seal.json")
        self.assertEqual(self.calibration_args, [
            self.args.output / "aa-qualification.json", "--calibration-sha256", seal["calibration_sha256"],
        ])
        self.assertEqual(json.loads((self.args.output / "progress.json").read_bytes())["ab_workers"], 4)

    def test_edit_after_calibration_stops_before_candidate(self):
        self.change_calibration_after_ab_starts = True
        with self.assertRaisesRegex(ValueError, "Frozen HTTP input changed"):
            self.collect()
        self.assertEqual(self.workers, [("aa", "baseline")] * 4 + [("ab", "baseline")])

    def test_static_inputs_bind_reservation_and_boundary_request_count(self):
        from tools import metax_http_evidence
        from tools import qualify_lm_http_performance

        def receipt(name):
            path = self.args.output / name
            path.write_text(name)
            return str(path), campaign.sha256_file(path)

        model, model_sha = receipt("model.json")
        overlay, overlay_sha = receipt("overlay.json")
        runtime, runtime_sha = receipt("environment.json")
        benchmark, benchmark_sha = receipt("benchmark.py")
        reservation, reservation_sha = receipt("reservation.json")
        device = {"index": 0, "pci": "0000:08:00.0", "name": "MetaX C500"}
        plan = {
            **self.plan, "platform": "metax", "schema_version": 1,
            "metrics": qualify_lm_http_performance.METRICS,
            "sessions": {f"session-{n}": 10 for n in range(3)},
            "workload": {"cases": [{"id": f"sse-{n}"} for n in range(3)], "measured_waves": 60},
            "service": dict.fromkeys(metax_http_evidence.SERVICE_FIELDS) | {"device": "metax", "enable_graph": False},
            "gpu_identity": device, "runtime": {"environment_lock": runtime, "cpu_affinity": [4, 5]},
            "reservation": {"scope": "exclusive_device_window", "device": device,
                            "start_unix_ns": 10, "end_unix_ns": 20,
                            "evidence_path": reservation, "evidence_sha256": reservation_sha},
            "prompt_tokens": 244, "model_manifest_sha256": "fixture",
            "model_lock_sha256": model_sha, "environment_lock_sha256": runtime_sha,
            "overlay_sha256": overlay_sha, "benchmark_sha256": benchmark_sha,
            "artifacts": {}, "job_templates_sha256": {},
        }
        job_fields = {name: plan[name] for name in campaign.PLAN_JOB_FIELDS}
        for role in ("baseline", "candidate"):
            wheel, wheel_sha = receipt(role + ".whl")
            path = self.args.output / (role + ".json")
            campaign.write_json_new(path, {
                **job_fields, "platform": "metax", "preflight": False,
                "wheel": wheel, "wheel_sha256": wheel_sha, "model_lock": model,
                "overlay": {"lock": overlay, "sha256": overlay_sha}, "runner": benchmark,
                "manifest": {"pip_installed": True,
                             "native_files": {"infinilm/_lib/libinfiniops.so": role}},
            })
            setattr(self.args, f"{role}_job", path)
            plan["job_templates_sha256"][role] = campaign.sha256_file(path)
            plan["artifacts"][role] = {"wheel_sha256": wheel_sha, "ops_sha256": role}
        self.args.plan.write_text(json.dumps(plan))
        self.args.plan_sha256 = campaign.sha256_file(self.args.plan)
        _, _, requests = campaign.verify_campaign(self.args)
        self.assertEqual(requests, 10800)
        Path(reservation).write_text("different reserved window")
        with self.assertRaisesRegex(ValueError, "Frozen HTTP input changed"):
            campaign.verify_campaign(self.args)
