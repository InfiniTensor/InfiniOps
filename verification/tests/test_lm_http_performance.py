"""Check HTTP terminal evidence and process-paired quantile aggregation."""

import importlib.util
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


def load(name):
    path = Path(__file__).resolve().parents[1] / "tools" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


http = load("benchmark_lm_http")
grader = load("qualify_lm_http_performance")
metax = load("metax_http_evidence")


class HttpEvidenceTests(unittest.TestCase):
    def test_pool_requests_before_computing_rank_quantiles(self):
        low = [{"first_content_ns": 1, "request_ns": 2}] * 100
        high = [{"first_content_ns": 3, "request_ns": 4}] * 100
        metrics = grader.aggregate([{"samples": low, "elapsed_ns": 1000},
                                    {"samples": high, "elapsed_ns": 1000}])
        self.assertEqual(metrics["request_ns_p50"], 2)
        self.assertEqual(metrics["first_content_ns_p99"], 3)
        self.assertEqual(metrics["requests_per_second"], 100_000_000)

    def test_10000_requests_required_on_each_arm(self):
        plan = {"schema_version": 1, "metrics": grader.METRICS,
                "sessions": {f"session-{i}": 10 for i in range(1, 4)},
                "workload": {"cases": [{"id": "short"}, {"id": "medium"}, {"id": "long"}], "measured_waves": 60}}
        self.assertEqual(len(grader.validate_plan(plan)), 180)
        plan["workload"]["measured_waves"] = 50
        with self.assertRaisesRegex(ValueError, "Fewer than 10,000"):
            grader.validate_plan(plan)

    def test_error_sse_does_not_count_as_a_completed_request(self):
        chunk = json.dumps({"id": "first", "choices": [{"delta": {"content": "error"}, "finish_reason": "error"}]})
        response = io.BytesIO(("data: " + chunk + "\n\ndata: [DONE]\n\n").encode())
        response.status = 200
        response.getheader = lambda *_: "text/event-stream"
        with patch.object(http.http.client, "HTTPConnection") as connection:
            connection.return_value.getresponse.return_value = response
            with self.assertRaisesRegex(RuntimeError, "Incomplete or errored completion"):
                http.stream_request(1, "test", b"{}")

    def test_default_cuda_worker_environment_is_preserved(self):
        job = {"preflight": False, "runtime": {"visible_devices": "3", "nccl_library": "/nccl/libnccl.so",
                                                "cuda_root": "/cuda"}}
        self.assertFalse(http.is_metax(job))
        env = http.worker_environment(job, Path("/work"))
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "3")
        self.assertEqual(env["LD_LIBRARY_PATH"], f"{Path('/nccl')}:/cuda/lib64")
        job["preflight"] = True
        self.assertEqual(http.worker_environment(job, Path("/work"))["CUDA_VISIBLE_DEVICES"], "")

    def test_metax_uses_locked_paths_and_unmasked_device(self):
        job = {"platform": "metax", "manifest": {"root": "/wheel"}}
        self.assertTrue(http.is_metax(job))
        env = http.worker_environment(job, Path("/work"), {"library_paths": ["/maca/lib", "/bridge"]})
        self.assertEqual(env["LD_LIBRARY_PATH"], f"{Path('/wheel/infinilm/_lib')}:/maca/lib:/bridge")
        self.assertNotIn("CUDA_VISIBLE_DEVICES", env)
        self.assertNotIn("LD_PRELOAD", env)

    def test_metax_smi_checks_pci_and_sole_server_pid(self):
        header = "| 0     MetaX C500 | 0     Off | 0000:08:00.0 | 0% Disabled |\n| Process: |\n"
        identity = {"index": 0, "name": "MetaX C500", "pci": "0000:08:00.0"}
        self.assertIsNone(metax.validate_device_report(header + "| no process found |", identity, None))
        owner = header + "| 0    800 python 2651 |\n"
        self.assertIsNone(metax.validate_device_report(owner, identity, 800))
        with self.assertRaisesRegex(RuntimeError, "sole device owner"):
            metax.validate_device_report(owner + "| 0    900 python 2651 |", identity, 800)
        with self.assertRaisesRegex(RuntimeError, "device identity"):
            metax.validate_device_report(owner.replace("08:00.0", "09:00.0"), identity, 800)

    def test_metax_initial_mode_restores_the_native_method(self):
        class Native:
            def forward(self):
                return SimpleNamespace(execution_report=metax.EAGER_REPORT)

        class InferEngine(Native):
            pass

        engine = InferEngine()
        runner = SimpleNamespace(model_engine=engine)
        server = SimpleNamespace(engine=SimpleNamespace(config=SimpleNamespace(enable_graph=False),
                                                         engine=SimpleNamespace(model_runner=runner)))
        original = Native.forward
        with TemporaryDirectory() as location, patch.dict(
                sys.modules, {"infinilm.infer_engine": SimpleNamespace(InferEngine=InferEngine)}):
            path = Path(location)
            metax.capture_initial_mode(server, path)
            engine.forward()
            self.assertIsNot(Native.forward, original)
            engine.forward()
            self.assertIs(Native.forward, original)
            self.assertEqual(http.read(path / "initial-execution.json"), {
                "method_restored": True, "native_reports": [metax.EAGER_REPORT] * 2,
            })

    def test_formal_assessor_rejects_metax_smoke_and_platform_drift(self):
        plan = {"platform": "metax"}
        with self.assertRaisesRegex(ValueError, "differs from plan"):
            grader.validate_platform_capture(plan, {}, {}, {})
        with self.assertRaisesRegex(ValueError, "reservation differs"):
            grader.validate_platform_capture(plan, {"platform": "metax", "measurement_kind": "smoke"},
                                             {"measurement_kind": "smoke"}, {})

    def test_formal_metax_receipt_binds_runtime_and_exclusive_window(self):
        device = {"index": 0, "name": "MetaX C500", "pci": "0000:08:00.0"}
        plan = {
            "platform": "metax", "service": {"device": "metax", "enable_graph": False},
            "gpu_identity": device, "runtime": {"cpu_affinity": [4, 5, 6, 7]},
            "reservation": {"scope": "exclusive_device_window", "device": device,
                            "start_unix_ns": 1, "end_unix_ns": 9},
            "prompt_tokens": 244, "model_manifest_sha256": "model",
            "shared_rt_sha256": "rt", "shared_ccl_sha256": "ccl",
        }
        job = {**plan, "measurement_kind": "formal"}

        def snapshot(phase, tick, pid=None):
            header = "| 0 MetaX C500 | 0 Off | 0000:08:00.0 | 0% Disabled |\n| Process: |\n"
            process = "| no process found |" if pid is None else f"| 0 {pid} python 2651 |\n"
            return {"phase": phase, "status": "OBSERVED", "identity": device, "allowed_pid": pid,
                    "commands": [{"started_unix_ns": tick, "stdout": header + process,
                                  "argv": ["/usr/bin/mx-smi", "-i", "0"]}]}

        result = {
            "measurement_kind": "formal", "nonstreaming": {"prompt_tokens": 244}, "listeners": ["0100007F:0800"],
            "execution_witness": {"method_restored": True, "native_reports": [metax.EAGER_REPORT] * 2},
            "identity": {"pid": 100, "native": {"project": {
                "infinilm/_lib/libinfinirt.so": {"sha256": "rt"},
                "infinilm/_lib/libinfiniccl.so": {"sha256": "ccl"},
                "infinilm/_lib/libinfinilm_runtime.so": {"sha256": "lm"},
            }}},
            "idle_observations": [snapshot("admission-first", 2), snapshot("admission-second", 3),
                                  snapshot("released", 8)],
            "device_observations": [snapshot("before_http_requests", 4, 100),
                                    snapshot("after_http_requests", 6, 100)],
        }
        artifact = {"lm_runtime_sha256": "lm"}
        self.assertIsNone(grader.validate_platform_capture(plan, job, result, artifact))
        result["idle_observations"][-1]["commands"][0]["started_unix_ns"] = 10
        with self.assertRaisesRegex(ValueError, "outside the locked exclusive window"):
            grader.validate_platform_capture(plan, job, result, artifact)
        result["idle_observations"][-1]["commands"][0]["started_unix_ns"] = 8
        after = result["device_observations"][1]["commands"][0]
        raw = after["stdout"]
        after["stdout"] += "| 0 101 unrelated 182 |\n"
        with self.assertRaisesRegex(ValueError, "Invalid raw MetaX device report.*sole device owner"):
            grader.validate_platform_capture(plan, job, result, artifact)
        after["stdout"] = raw
        after["argv"] = ["/usr/bin/mx-smi", "-i", "1"]
        with self.assertRaisesRegex(ValueError, "device query differs"):
            grader.validate_platform_capture(plan, job, result, artifact)
