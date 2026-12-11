"""Synthetic report-boundary tests only; no real model/performance evidence."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile


TOOL = Path(__file__).resolve().parents[1] / "tools/compare_lm_performance.py"
SPEC = importlib.util.spec_from_file_location("compare_lm_performance", TOOL)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


GPU = {"1": {"uuid": "GPU-test-one", "pci_bus_id": "0000:01:00.0"}}
PID_POLICY = {
    "strategy": "direct_local_pid",
    "namespace": "pid:[123]",
    "nvidia_smi_sha256": "7" * 64,
    "probe_stdout": "/original/pid-probe.json",
    "probe_stdout_sha256": "8" * 64,
    "probe_script_sha256": "9" * 64,
}


def observation(phase, pid):
    return {
        "phase": phase,
        "idle_required": pid is None,
        "allowed_pid": pid,
        "status": "OBSERVED",
        "identity": copy.deepcopy(GPU),
        "selected_compute_processes": []
        if pid is None
        else [{"uuid": "GPU-test-one", "pid": pid, "process_name": "python3"}],
        "telemetry": {"status": "UNAVAILABLE", "reason": "synthetic"},
    }


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.runner = self.root / "runner.py"
        self.runner.write_text("# frozen synthetic runner bytes\n")
        self.sequence = 0

    def test_grade_frozen_abba_collections_and_reject_reused_or_wrong_artifacts(self):
        sys.path.insert(0, str(TOOL.parent))
        self.addCleanup(sys.path.remove, str(TOOL.parent))
        from qualify_lm_model_performance import OPS, grade, installed_candidate_plan

        sessions = []
        for number in range(3):
            name = f"session-{number}"
            aa = self.collection(f"{name}-aa", "aa", blocks=10)
            ab = self.collection(f"{name}-ab", "ab", aa, blocks=10, scale=2)
            sessions.append({"profile": "qwen-eager", "session": name,
                             "runner": self.runner.name, "aa": aa.name, "ab": ab.name})
        protocol = M.read_json(self.root / sessions[0]["aa"] / "report.json")["protocol_fingerprint"]
        plan = {"schema_version": 1, "runner_sha256": M.digest(self.runner),
                "artifacts": {"baseline": {"wheel_sha256": "a" * 64, "ops_sha256": "a" * 64},
                              "candidate": {"wheel_sha256": "b" * 64, "ops_sha256": "b" * 64}},
                "profiles": {"qwen-eager": {"protocol_fingerprint": protocol,
                                            "metrics": {"stable_reset_request.decode_ns": "stable"}}},
                "sessions": {row["session"]: 10 for row in sessions}}
        aa_manifest = {"schema_version": 1, "sessions": [
            {key: value for key, value in row.items() if key != "ab"} for row in sessions]}
        plan_sha = hashlib.sha256(M.canonical(plan)).hexdigest()
        calibration = grade(plan, plan_sha, aa_manifest, self.root)
        self.assertEqual(calibration["status"], "CALIBRATION_READY")
        ab_manifest = {"schema_version": 1, "sessions": sessions}
        result = grade(plan, plan_sha, ab_manifest, self.root, calibration=calibration)
        self.assertEqual(result["status"], "FORMAL_MODEL_METRICS_EVALUATED")
        self.assertEqual([policy["status"] for policy in result["policies"].values()], ["FAIL", "FAIL"])
        self.assertEqual(result["policies"]["strict"]["metrics"]["qwen-eager/stable_reset_request.decode_ns"]["pairs"], 30)
        wrong = copy.deepcopy(plan)
        wrong["artifacts"]["candidate"]["ops_sha256"] = "d" * 64
        with self.assertRaisesRegex(ValueError, "runtime artifact differs"):
            grade(wrong, plan_sha, ab_manifest, self.root, calibration=calibration)

        # Exercise an installed-artifact rebind using synthetic fixture bytes.
        wheel = self.root / "rebuilt.whl"
        installed = self.root / "rebuilt-installed"
        files = {"infinilm/infer_engine.py": b"fixed api fixture"}
        files.update({"infinilm/_lib/" + name: name.encode() for name in
                      ("libinfiniops.so", "libinfinirt.so", "libinfiniccl.so")})
        with zipfile.ZipFile(wheel, "w") as archive:
            for name, content in files.items():
                archive.writestr(name, content)
                target = installed / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
        native = {name: M.digest(installed / name) for name in files if name.endswith(".so")}
        build = self.root / "rebuilt-report.json"
        write(build, {"status": "BUILT_AND_IMPORTED", "lm_built": True,
                      "work_sources_after": {"status": "verified"},
                      "native_load": {"sdk_prefix_used_for_loading": False},
                      "sdk_before": {"files": {"lib/libinfiniops.so": native[OPS]}},
                      "wheel": {"wheel_sha256": M.digest(wheel), "native_files": native}})
        with patch("benchmark_lm.LM_API_HASH", M.digest(installed / "infinilm/infer_engine.py")):
            rebound = installed_candidate_plan(plan, wheel, build, installed)
            self.assertEqual(rebound, {**plan, "artifacts": {**plan["artifacts"], "candidate":
                             {"wheel_sha256": M.digest(wheel), "ops_sha256": native[OPS]}}})
            rebound_digest = hashlib.sha256(M.canonical(rebound) + b"\n").hexdigest()
            recalibrated = grade(rebound, rebound_digest, aa_manifest, self.root)
            self.assertEqual(recalibrated["status"], "CALIBRATION_READY")
            self.assertEqual(calibration["aa_reports"], recalibrated["aa_reports"])
            self.assertNotEqual(calibration["plan_sha256"], recalibrated["plan_sha256"])
            with self.assertRaisesRegex(ValueError, "runtime artifact differs"):
                grade(rebound, rebound_digest, ab_manifest, self.root, calibration=recalibrated)
            (installed / OPS).write_bytes(b"different Ops")
            with self.assertRaisesRegex(ValueError, "installed wheel byte mismatch"):
                installed_candidate_plan(plan, wheel, build, installed)

        reused = copy.deepcopy(aa_manifest)
        reused["sessions"][1]["aa"] = reused["sessions"][0]["aa"]
        with self.assertRaisesRegex(ValueError, "duplicate collection"):
            grade(plan, plan_sha, reused, self.root)
        with self.assertRaisesRegex(ValueError, "frozen profile/session"):
            grade(plan, plan_sha, {"schema_version": 1, "sessions": aa_manifest["sessions"][:2]}, self.root)

    def collection(self, name, comparison, aa=None, blocks=1, requests=3, scale=2):
        directory = self.root / name
        directory.mkdir()
        artifacts = {}
        for label in ("baseline", "candidate"):
            artifacts[label] = {
                "wheel": "/original/" + label + ".whl",
                "wheel_sha256": (
                    "b" if comparison == "ab" and label == "candidate" else "a"
                )
                * 64,
                "build_report": "/original/" + label + "-build.json",
                "build_report_sha256": "c" * 64,
                "installed_root": None,
            }
        config = {
            "comparison": comparison,
            "schema_version": 1,
            "output_root": "/original/" + name,
            "calibration": None
            if aa is None
            else {
                "report": "/original/" + aa.name + "/report.json",
                "sha256": M.digest(aa / "report.json"),
            },
            "environment_lock": "/original/env.json",
            "environment_lock_sha256": "d" * 64,
            "model": {
                "kind": "checkpoint",
                "root": "/original/model",
                "lock": "/original/model.json",
                "lock_sha256": "e" * 64,
            },
            "artifacts": artifacts,
            "runtime": {
                "cuda_root": "/cuda",
                "nccl_library": "/libnccl.so",
                "nccl_sha256": "f" * 64,
                "pid_namespace": copy.deepcopy(PID_POLICY),
                "visible_devices": "1",
                "tensor_parallel_size": 1,
            },
            "protocol": {
                "blocks": blocks,
                "requests_per_process": requests,
                "warmup_requests": 1,
                "prompt_token_ids": [1, 7, 13],
                "batch_size": 1,
                "decode_tokens": 2,
                "max_cache_len": 128,
                "graph": False,
                "attention_backend": "default",
            },
        }
        p = config["protocol"]
        fingerprint = hashlib.sha256(
            M.canonical(
                {
                    "protocol": p,
                    "runtime": config["runtime"],
                    "model_lock_sha256": "e" * 64,
                    "environment_lock_sha256": "d" * 64,
                    "runner_sha256": M.digest(self.runner),
                }
            )
        ).hexdigest()
        wheels = {}
        for label in ("baseline", "candidate"):
            native = {
                "infinilm/_lib/libinfiniops.so": artifacts[label]["wheel_sha256"],
                "infinilm/_lib/libinfinirt.so": "1" * 64,
                "infinilm/_lib/libinfiniccl.so": "2" * 64,
            }
            wheels[label] = {
                "root": "/original/" + name + "/wheels/" + label,
                "files": native,
                "native_files": native,
                "manifest_sha256": hashlib.sha256(M.canonical(native)).hexdigest(),
                "pip_installed": True,
            }
        schedule = M.expected_schedule(p)
        report = {
            "status": "OBSERVATIONS_RECORDED",
            "performance_qualified": False,
            "comparison": comparison,
            "protocol_fingerprint": fingerprint,
            "artifact_wheel_sha256": {
                k: v["wheel_sha256"] for k, v in artifacts.items()
            },
            "inputs_before": {"model_manifest": "3" * 64, "python_sha256": "4" * 64},
            "inputs_after": {"model_manifest": "3" * 64, "python_sha256": "4" * 64},
            "data_exclusion_count": 0,
            "correctness_equal": True,
            "schedule": schedule,
            "gpu_identity": copy.deepcopy(GPU),
            "device_observations": [],
            "runs": [],
            "raw_block_ratios": [],
        }
        for entry in schedule:
            self.sequence += 1
            pid = self.sequence + 1000
            factor = (
                scale if comparison == "ab" and entry["label"] == "candidate" else 1
            )
            wheel = wheels[entry["label"]]
            loaded = {
                "project": {
                    n: {"path": wheel["root"] + "/" + n, "sha256": h}
                    for n, h in wheel["native_files"].items()
                },
                "mapped_elf_files": {"/lib/libc.so.6": "5" * 64},
                "system_runtime_identity": {"libc.so.6": "5" * 64},
            }
            tokens = [[17]] * 3
            phases = [("first", 0), ("warmup", 0)] + [
                ("stable_reset_request", i) for i in range(requests)
            ]
            result = {
                "status": "OBSERVATIONS_RECORDED",
                "entry": entry,
                "protocol_fingerprint": fingerprint,
                "worker_pid": pid,
                "engine_prepare_ns": 100 * factor,
                "load_finalize_initial_graph_ns": 200 * factor,
                "correctness": {
                    "token_ids": tokens,
                    "per_step_float32_logits_sha256": ["6" * 64] * 3,
                    "full_logits_checked_outside_timing": True,
                    "greedy": True,
                },
                "samples": [
                    {
                        "phase": phase,
                        "index": i,
                        "prefill_ns": 10 * factor,
                        "decode_ns": 20 * factor,
                        "request_ns": 30 * factor,
                        "reset_and_recompile_ns": 0
                        if phase == "first"
                        else 40 * factor,
                        "token_ids": tokens,
                        "execution_reports": [{"mode": "eager"}] * 3,
                    }
                    for phase, i in phases
                ],
                "loaded_before": loaded,
                "loaded_after": copy.deepcopy(loaded),
                "host_uname": ["Linux", "fixture", "kernel", "version", "x86_64"],
                "cpu_affinity": [0],
                "gpu_identity": copy.deepcopy(GPU),
                "device_observations": [
                    observation("loaded", pid),
                    observation("finished", pid),
                ],
            }
            identity = {
                "local_pid": pid,
                "procfs_pid": pid,
                "namespace_pids": [pid],
                "pid_namespace": "pid:[123]",
                "nvml_mapping": "direct_local_pid",
                "allowed_nvml_pid": pid,
            }
            result.update(
                process_identity=identity,
                process_identity_after=copy.deepcopy(identity),
                pid_namespace_proof=copy.deepcopy(PID_POLICY),
            )
            base = directory / entry["run_id"]
            base.mkdir()
            (base / "process.log").write_text("synthetic " + str(pid))
            (base / "validation-final-logits.npy").write_bytes(
                b"synthetic array fixture, not a real tensor"
            )
            result["validation_final_logits_sha256"] = M.digest(
                base / "validation-final-logits.npy"
            )
            write(base / "worker-report.json", result)
            report["runs"].append(
                {
                    **entry,
                    "exit": 0,
                    "pid": pid,
                    "report_sha256": M.digest(base / "worker-report.json"),
                    "log_sha256": M.digest(base / "process.log"),
                    "result": result,
                }
            )
            report["device_observations"].append(
                {
                    "run_id": entry["run_id"],
                    "observations": [
                        observation("pre_worker_idle_0", None),
                        observation("pre_worker_idle_1", None),
                    ],
                }
            )
        write(directory / "config.json", config)
        write(directory / "wheel-manifests.json", wheels)
        write(directory / "report.json", report)
        return directory

    def fixture(self, blocks=1, requests=3, session="one"):
        aa = self.collection(session + "-aa", "aa", blocks=blocks, requests=requests)
        ab = self.collection(
            session + "-ab", "ab", aa, blocks=blocks, requests=requests
        )
        entry = {
            "profile": "qwen-tp1-eager",
            "session": session,
            "runner": self.runner.name,
            "aa": aa.name,
            "ab": ab.name,
        }
        return {"schema_version": 1, "sessions": [entry]}, aa, ab

    def update_worker(self, directory, index, change):
        report = M.read_json(directory / "report.json")
        run = report["runs"][index]
        change(run["result"])
        path = directory / run["run_id"] / "worker-report.json"
        write(path, run["result"])
        run["report_sha256"] = M.digest(path)
        write(directory / "report.json", report)

    def test_nine_metrics_recomputed_not_producer_ratios(self):
        manifest, _, ab = self.fixture(requests=7)
        report = M.read_json(ab / "report.json")
        report["raw_block_ratios"] = [
            {"block": 0, "candidate_over_baseline": {m: 0.1 for m in M.METRICS}}
        ]
        write(ab / "report.json", report)
        result = M.compare(manifest, self.root)
        profile = result["profiles"]["qwen-tp1-eager"]
        self.assertFalse(result["performance_qualified"])
        self.assertTrue(result["evidence_insufficient"])
        self.assertEqual(profile["counts"]["ab_paired_blocks"], 1)
        self.assertEqual(profile["counts"]["ab_processes"], 4)
        self.assertEqual(len(profile["ab_metrics"]), 9)
        for metric in profile["ab_metrics"].values():
            self.assertAlmostEqual(metric["geomean_ratio"], 2)
        self.assertFalse(
            profile["sessions"][0]["ab"]["validation"][
                "producer_ratios_match_recomputed"
            ]
        )
        self.assertEqual(len(profile["observed_slower_metrics"]), 9)

    def test_raw_math_matches_actual_runner_for_unequal_process_observations(self):
        # Importing this module loads definitions only; no model, CUDA, or child process.
        spec = importlib.util.spec_from_file_location(
            "benchmark_lm_for_comparison_test", TOOL.with_name("benchmark_lm.py")
        )
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        manifest, _, ab = self.fixture(requests=7)

        def vary(result):
            position = result["entry"]["position"]
            result["engine_prepare_ns"] += 13 * position
            for sample in result["samples"]:
                sample["prefill_ns"] += 3 * position + sample["index"]
                sample["decode_ns"] += 5 * position + sample["index"]
                sample["request_ns"] = sample["prefill_ns"] + sample["decode_ns"]

        for index in range(4):
            self.update_worker(ab, index, vary)
        report = M.read_json(ab / "report.json")
        expected = runner.block_ratios(report["runs"])
        report["raw_block_ratios"] = [expected]
        write(ab / "report.json", report)
        actual = M.compare(manifest, self.root)["profiles"]["qwen-tp1-eager"]
        collection = actual["sessions"][0]["ab"]
        self.assertTrue(collection["validation"]["producer_ratios_match_recomputed"])
        for metric in M.METRICS:
            self.assertAlmostEqual(
                collection["blocks"][0]["candidate_over_baseline"][metric],
                expected["candidate_over_baseline"][metric],
            )
        self.assertEqual(actual["counts"]["ab_paired_blocks"], 1)
        self.assertEqual(actual["counts"]["ab_processes"], 4)

    def test_thirty_blocks_three_sessions_still_not_performance_pass(self):
        manifest = {"schema_version": 1, "sessions": []}
        for index in range(3):
            one, _, _ = self.fixture(blocks=10, session=str(index))
            manifest["sessions"].extend(one["sessions"])
        result = M.compare(manifest, self.root)
        self.assertFalse(result["evidence_insufficient"])
        self.assertFalse(result["performance_qualified"])
        self.assertIsNone(result["confidence_intervals"])
        self.assertEqual(
            result["profiles"]["qwen-tp1-eager"]["counts"]["ab_processes"], 120
        )

    def test_duplicate_collection_cannot_inflate_sessions(self):
        manifest, _, _ = self.fixture()
        another = {**manifest["sessions"][0], "session": "pretend-session"}
        manifest["sessions"].append(another)
        with self.assertRaisesRegex(ValueError, "duplicate AB"):
            M.compare(manifest, self.root)

    def test_reused_aa_is_counted_once_and_cloned_aa_is_rejected(self):
        manifest, aa, _ = self.fixture()
        for index in (2, 3):
            ab = self.collection("reuse-ab" + str(index), "ab", aa)
            manifest["sessions"].append(
                {
                    "profile": "qwen-tp1-eager",
                    "session": str(index),
                    "runner": self.runner.name,
                    "aa": aa.name,
                    "ab": ab.name,
                }
            )
        result = M.compare(manifest, self.root)
        profile = result["profiles"]["qwen-tp1-eager"]
        self.assertEqual(profile["counts"]["aa_collections"], 1)
        self.assertEqual(profile["counts"]["ab_collections"], 3)
        self.assertTrue(profile["evidence_insufficient"])
        clone = self.root / "cloned-aa"
        import shutil

        shutil.copytree(aa, clone)
        report = M.read_json(clone / "report.json")
        report["warning"] = "different serialization cannot create a new session"
        write(clone / "report.json", report)
        config = M.read_json(clone / "config.json")
        config["output_root"] = "/original/cloned-aa"
        write(clone / "config.json", config)
        ab = self.collection("clone-ab", "ab", clone)
        manifest["sessions"].append(
            {
                "profile": "qwen-tp1-eager",
                "session": "fake",
                "runner": self.runner.name,
                "aa": clone.name,
                "ab": ab.name,
            }
        )
        with self.assertRaisesRegex(ValueError, "reused AA worker"):
            M.compare(manifest, self.root)

    def test_aa_fingerprint_baseline_and_calibration_hash(self):
        for key in ("fingerprint", "baseline", "calibration"):
            with self.subTest(key=key):
                manifest, aa, ab = self.fixture(session=key)
                if key == "fingerprint":
                    config = M.read_json(aa / "config.json")
                    config["protocol"]["prompt_token_ids"] = [1, 7, 14]
                    write(aa / "config.json", config)
                elif key == "baseline":
                    config = M.read_json(aa / "config.json")
                    config["artifacts"]["baseline"]["wheel_sha256"] = "9" * 64
                    write(aa / "config.json", config)
                else:
                    config = M.read_json(ab / "config.json")
                    config["calibration"]["sha256"] = "0" * 64
                    write(ab / "config.json", config)
                with self.assertRaises(ValueError):
                    M.compare(manifest, self.root)

    def test_missing_duplicate_bad_raw_and_correctness_rejected(self):
        changes = [
            lambda r: r["samples"].pop(),
            lambda r: r["samples"].append(r["samples"][-1]),
            lambda r: r["samples"][0].update(request_ns=31),
            lambda r: r["samples"][0].update(prefill_ns=True),
            lambda r: r["correctness"]["per_step_float32_logits_sha256"].__setitem__(
                0, "0" * 64
            ),
            lambda r: r["loaded_after"]["system_runtime_identity"].update(
                {"libc.so.6": "0" * 64}
            ),
            lambda r: r["device_observations"][0]["selected_compute_processes"].append(
                {"uuid": "GPU-test-one", "pid": 999999}
            ),
            lambda r: r["process_identity_after"].update(pid_namespace="pid:[456]"),
            lambda r: r["process_identity"].update(allowed_nvml_pid=999999),
            lambda r: r["pid_namespace_proof"].update(probe_stdout_sha256="0" * 64),
        ]
        for i, change in enumerate(changes):
            manifest, _, ab = self.fixture(session="invalid" + str(i))
            self.update_worker(ab, 1, change)
            with self.subTest(i=i), self.assertRaises(ValueError):
                M.compare(manifest, self.root)

    def test_original_worker_bytes_are_verified(self):
        manifest, _, ab = self.fixture()
        report = M.read_json(ab / "report.json")
        worker = ab / report["runs"][0]["run_id"] / "worker-report.json"
        worker.write_bytes(worker.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "byte identity"):
            M.compare(manifest, self.root)

    def test_large_outlier_retained_and_one_slow_metric_not_cancelled(self):
        manifest, _, ab = self.fixture()
        self.update_worker(ab, 1, lambda r: r.update(engine_prepare_ns=2000000))
        result = M.compare(manifest, self.root)
        profile = result["profiles"]["qwen-tp1-eager"]
        self.assertGreater(
            profile["ab_metrics"]["engine_prepare_ns"]["geomean_ratio"], 100
        )
        self.assertIn("engine_prepare_ns", profile["observed_slower_metrics"])
        self.assertEqual(
            profile["sessions"][0]["ab"]["processes"][1]["per_process_ns"][
                "engine_prepare_ns"
            ],
            2000000,
        )

    def test_runner_source_mismatch_rejected(self):
        manifest, _, _ = self.fixture()
        self.runner.write_text("different runner")
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            M.compare(manifest, self.root)

    def test_cli_under_optimization_and_failure_no_overwrite(self):
        manifest, _, ab = self.fixture()
        path = self.root / "manifest.json"
        write(path, manifest)
        output = self.root / "summary.json"
        argv = [
            sys.executable,
            "-O",
            str(TOOL),
            "--manifest",
            str(path),
            "--output",
            str(output),
        ]
        success = subprocess.run(argv, capture_output=True)
        self.assertEqual(success.returncode, 0, success.stderr.decode())
        original = output.read_bytes()
        again = subprocess.run(argv, capture_output=True)
        self.assertNotEqual(again.returncode, 0)
        self.assertEqual(output.read_bytes(), original)
        report = M.read_json(ab / "report.json")
        report["runs"].pop()
        write(ab / "report.json", report)
        argv[-1] = str(self.root / "failed.json")
        failure = subprocess.run(argv, capture_output=True)
        self.assertEqual(failure.returncode, 1)
        failed = M.read_json(self.root / "failed.json")
        self.assertEqual(failed["status"], "INVALID_EVIDENCE")
        self.assertFalse(failed["performance_qualified"])

    def test_json_duplicate_and_nonfinite_rejected(self):
        path = self.root / "bad.json"
        for raw in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}'):
            path.write_text(raw)
            with self.assertRaises(ValueError):
                M.read_json(path)


if __name__ == "__main__":
    unittest.main()
