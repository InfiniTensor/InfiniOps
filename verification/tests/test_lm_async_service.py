"""Test the acceptance harness's cancellation checks without a device."""
import asyncio
from hashlib import sha256
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch


TOOL = Path(__file__).resolve().parents[1] / "tools/validate_lm_async_service.py"
spec = importlib.util.spec_from_file_location("service_acceptance", TOOL)
service = importlib.util.module_from_spec(spec)
spec.loader.exec_module(service)
handoff_spec = importlib.util.spec_from_file_location(
    "service_handoff", TOOL.with_name("verify_lm_service_handoff.py"))
handoff = importlib.util.module_from_spec(handoff_spec)
handoff_spec.loader.exec_module(handoff)


class AsyncServiceAcceptanceTests(unittest.TestCase):
    def exercise(self, honor_cancel, interruption_report=None, *, diverge=False, failure_report=None,
                 diagnose_prefix=False, compare_warm_prefix=False, wrong_hits=False):
        engine = None
        length, canceled = SimpleNamespace(value="length"), SimpleNamespace(value="canceled")

        class Engine:
            def __init__(self, **_):
                nonlocal engine
                engine = self
                self.stopped = False
                self.engine = SimpleNamespace(scheduler=SimpleNamespace(
                    schedule=lambda: SimpleNamespace(is_prefill=True, scheduled_requests=[self.scheduled_request])))

            def start(self):
                pass

            def stop(self):
                self.stopped = True

            def is_healthy(self):
                return True

            def add_request(self, messages, request_id, prompt_token_ids, sampling_params):
                if messages is not None:
                    raise ValueError("expected the pre-tokenized request path")
                cached = 512 if request_id == "isolated-long-warm" else 0
                if not wrong_hits and request_id.startswith(("warm-before-cancel-", "after-cancel-")):
                    cached = 256 * (len(prompt_token_ids) // 256)
                return SimpleNamespace(request_id=request_id, start=len(prompt_token_ids),
                                       limit=sampling_params.max_tokens, aborted=False,
                                       is_finished=lambda: False, num_local_cached_tokens=cached,
                                       num_computed_tokens=cached, get_prompt_length=lambda: len(prompt_token_ids))

            def add_aborted_req(self, request):
                if honor_cancel:
                    request.aborted = True

            async def stream_request(self, request, **_):
                if diagnose_prefix or compare_warm_prefix:
                    self.scheduled_request = request
                    self.engine.scheduler.schedule()
                for index in range(request.limit):
                    if request.aborted:
                        yield SimpleNamespace(request_id=request.request_id, token_id=-1, finished=True,
                                              finish_reason=canceled)
                        return
                    finished = index == request.limit - 1
                    divergent = ("warm-before-cancel-0", "after-cancel-0") if compare_warm_prefix else (
                        "after-cancel-1", "warm-before-cancel-0")
                    changed = diverge and request.request_id in divergent and index == 2
                    yield SimpleNamespace(request_id=request.request_id, token_id=request.start + index + changed,
                                          finished=finished, finish_reason=length if finished else None)

        modules = {
            "infinilm.llm.llm": {"AsyncLLMEngine": Engine},
            "infinilm.llm.request": {"FinishReason": SimpleNamespace(LENGTH=length, CANCELED=canceled)},
            "infinilm.llm.sampling_params": {"SamplingParams": SimpleNamespace},
        }
        imports = {}
        for name, values in modules.items():
            imports[name] = ModuleType(name)
            vars(imports[name]).update(values)
        benchmark = SimpleNamespace(
            verify_wheel_tree=lambda *_: None, observe_devices=lambda *_: None,
            loaded_identity=lambda *_: {"project": {}, "system_runtime_identity": {}},
        )
        job = {"manifest": {"root": ".", "native_files": {}}, "model_root": ".",
               "visible": "0", "gpu_identity": {"0": "test"}, "diagnose_prefix": diagnose_prefix,
               "compare_warm_prefix": compare_warm_prefix}
        if interruption_report is not None:
            job["interruption_report"] = str(interruption_report)
        with patch.dict(sys.modules, imports), patch.object(sys, "path", sys.path.copy()):
            try:
                return asyncio.run(service.exercise(job, benchmark, failure_report))
            finally:
                self.assertTrue(engine.stopped)

    def test_accepts_cancellation_and_clean_reuse(self):
        result = self.exercise(honor_cancel=True)
        self.assertEqual(result["after_cancel"], result["completed"])
        self.assertEqual(result["canceled"], {"tokens": [257], "finish": "canceled"})

    def test_rejects_engine_that_completes_instead_of_canceling(self):
        with self.assertRaisesRegex(RuntimeError, "did not accept cancellation"):
            self.exercise(honor_cancel=False)

    def test_records_divergent_post_cancel_tokens_without_accepting_them(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "service-failure.json"
            with self.assertRaisesRegex(RuntimeError, "did not recover"):
                self.exercise(honor_cancel=True, diverge=True, failure_report=report)
            evidence = service.read(report)
            self.assertTrue(evidence["healthy"])
            self.assertEqual(evidence["completed"][1]["tokens"][2], 259)
            self.assertEqual(evidence["after_cancel"][1]["tokens"][2], 260)
            self.assertEqual(evidence["peer"], evidence["completed"][2])

    def test_records_in_flight_token_before_abnormal_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "interruption.json"
            with patch.object(service.os, "_exit", side_effect=SystemExit(service.INTERRUPTED_EXIT)) as exit_process:
                with self.assertRaises(SystemExit):
                    self.exercise(honor_cancel=True, interruption_report=report)
                exit_process.assert_called_once_with(service.INTERRUPTED_EXIT)
            evidence = service.read(report)
            self.assertEqual(evidence["status"], "INTERRUPTED_AFTER_FIRST_TOKEN")
            self.assertEqual(evidence["request_id"], "interrupted")
            self.assertEqual(evidence["token"], 17)

    def test_prefix_diagnostic_records_mixed_output_difference_and_isolated_hit(self):
        result = self.exercise(honor_cancel=False, diverge=True, diagnose_prefix=True)
        self.assertNotEqual(result["completed"][0], result["warm_before_cancel"][0])
        self.assertEqual(result["isolated-long-cold"], result["isolated-long-warm"])
        trace = result["schedule"][-1]
        self.assertTrue(trace["prefill"])
        self.assertEqual(trace["requests"], [
            {"id": "isolated-long-warm", "prompt": 513, "cached": 512, "computed": 512},
        ])

    def test_prefix_acceptance_compares_recovery_to_warm_wave(self):
        result = self.exercise(honor_cancel=True, diverge=True, compare_warm_prefix=True)
        self.assertNotEqual(result["completed"], result["warm_before_cancel"])
        self.assertEqual(result["warm_before_cancel"], result["after_cancel"])

    def test_prefix_acceptance_fails_without_required_cache_hits(self):
        with self.assertRaisesRegex(RuntimeError, "warm-before-cancel prefix depths"):
            self.exercise(honor_cancel=True, compare_warm_prefix=True, wrong_hits=True)


class ServiceHandoffTests(unittest.TestCase):
    def test_validates_both_modes_and_checks_rolled_back_ops(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reports = {}
            for mode in ("prefix-off", "warm-prefix"):
                path = root / mode / "report.json"
                rows = []
                for phase, role, code in (("baseline", "old", 0), ("candidate", "new", 0),
                                          ("interrupted", "new", 86), ("restored", "old", 0)):
                    worker = path.parent / phase / "service-report.json"
                    worker.parent.mkdir(parents=True)
                    site = f"/install/{role}-{phase}"
                    load_path = f"{site}/{handoff.OPS_LIBRARY}"
                    evidence = {
                        "status": "INTERRUPTED_AFTER_FIRST_TOKEN" if code == 86 else "ASYNC_SERVICE_DRAINED",
                        "runtime": {
                            "project": {handoff.OPS_LIBRARY: {"path": load_path, "sha256": f"ops-{role}"}},
                            "mapped_elf_files": {load_path: f"ops-{role}"},
                        },
                    }
                    if mode == "warm-prefix" and code == 0:
                        evidence["warm_before_cancel"] = [{"tokens": [17], "finish": "length"}]
                    service.write(worker, evidence)
                    rows.append({"phase": phase, "exit_code": code, "wheel_sha256": f"wheel-{role}",
                                 "ops_sha256": f"ops-{role}", "site": site,
                                 "service_report_sha256": sha256(worker.read_bytes()).hexdigest()})
                service.write(path, {"status": "ASYNC_SERVICE_AND_ARCHIVED_ROLLBACK_AGREE_AFTER_PROCESS_EXIT",
                                     "recovery": {"report_sha256": "archive"}, "phases": rows})
                reports[mode] = path
            expected = {"archive_sha256": "archive",
                        "wheel_hashes": {"baseline": "wheel-old", "candidate": "wheel-new"},
                        "ops_hashes": {"baseline": "ops-old", "candidate": "ops-new"}}
            self.assertEqual(set(handoff.verify_handoff(reports, **expected)), set(reports))
            with self.assertRaisesRegex(ValueError, "warm-prefix baseline worker ran the wrong prefix scenario"):
                handoff.verify_handoff({**reports, "warm-prefix": reports["prefix-off"]}, **expected)
            invalid = service.read(reports["warm-prefix"])
            invalid["phases"][-1]["ops_sha256"] = "ops-new"
            service.write(reports["warm-prefix"], invalid)
            with self.assertRaisesRegex(ValueError, "warm-prefix restored"):
                handoff.verify_handoff(reports, **expected)
            invalid["phases"][-1]["ops_sha256"] = "ops-old"
            restored = reports["warm-prefix"].parent / "restored/service-report.json"
            raw = service.read(restored)
            mapping = raw["runtime"]["project"][handoff.OPS_LIBRARY]
            raw["runtime"]["mapped_elf_files"][mapping["path"]] = "ops-new"
            service.write(restored, raw)
            invalid["phases"][-1]["service_report_sha256"] = sha256(restored.read_bytes()).hexdigest()
            service.write(reports["warm-prefix"], invalid)
            with self.assertRaisesRegex(ValueError, "warm-prefix restored worker status or loaded Ops differs"):
                handoff.verify_handoff(reports, **expected)
            raw["runtime"]["mapped_elf_files"][mapping["path"]] = "ops-old"
            raw["runtime"]["mapped_elf_files"]["/other/libinfiniops.so"] = "ops-old"
            service.write(restored, raw)
            invalid["phases"][-1]["service_report_sha256"] = sha256(restored.read_bytes()).hexdigest()
            service.write(reports["warm-prefix"], invalid)
            with self.assertRaisesRegex(ValueError, "warm-prefix restored worker status or loaded Ops differs"):
                handoff.verify_handoff(reports, **expected)
