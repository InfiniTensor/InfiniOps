"""Protocol/timing/identity boundary tests; none are real model/GPU evidence."""

import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile
from contextlib import redirect_stdout

SPEC = importlib.util.spec_from_file_location(
    "benchmark_lm", Path(__file__).resolve().parents[1] / "tools/benchmark_lm.py"
)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def config(root):
    def artifact(label):
        return {
            "wheel": str(root / (label + ".whl")),
            "wheel_sha256": ("a" if label == "baseline" else "b") * 64,
            "build_report": str(root / (label + ".json")),
            "build_report_sha256": "c" * 64,
            "installed_root": None,
        }

    return {
        "schema_version": 1,
        "comparison": "ab",
        "output_root": str(root / "out"),
        "calibration": {"report": str(root / "aa.json"), "sha256": "0" * 64},
        "environment_lock": str(root / "env.json"),
        "environment_lock_sha256": "d" * 64,
        "model": {
            "kind": "checkpoint",
            "root": str(root / "model"),
            "lock": str(root / "model.json"),
            "lock_sha256": "e" * 64,
        },
        "artifacts": {label: artifact(label) for label in ("baseline", "candidate")},
        "runtime": {
            "cuda_root": str(root / "cuda"),
            "nccl_library": str(root / "nccl.so"),
            "nccl_sha256": "f" * 64,
            "visible_devices": "1,2",
            "tensor_parallel_size": 2,
            "pid_namespace": {
                "strategy": "direct_local_pid",
                "namespace": "pid:[4026540591]",
                "nvidia_smi_sha256": "1" * 64,
                "probe_stdout": str(root / "pid-probe.json"),
                "probe_stdout_sha256": "2" * 64,
                "probe_script_sha256": M.PID_PROBE_SCRIPT_HASH,
            },
        },
        "protocol": {
            "blocks": 2,
            "requests_per_process": 3,
            "warmup_requests": 1,
            "prompt_token_ids": [1, 7, 13],
            "batch_size": 3,
            "decode_tokens": 2,
            "max_cache_len": 128,
            "graph": False,
            "attention_backend": "default",
        },
    }


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.config = config(self.root)

    def test_batch_matrix_and_explicit_abba_no_adaptive_sample_count(self):
        for batch in (1, 3, 8):
            self.config["protocol"]["batch_size"] = batch
            M.validate(self.config)
        entries = M.schedule(self.config)
        self.assertEqual([e["label"] for e in entries], list(M.ORDER) * 2)
        self.assertEqual(len({e["run_id"] for e in entries}), 8)
        self.assertEqual([e["position"] for e in entries], [0, 1, 2, 3] * 2)

    def test_invalid_schema_types_counts_and_capacity_rejected(self):
        changes = [
            ("batch_size", 0),
            ("batch_size", 9),
            ("batch_size", True),
            ("blocks", 0),
            ("requests_per_process", 0),
            ("warmup_requests", 0),
            ("decode_tokens", float("nan")),
            ("graph", 1),
            ("prompt_token_ids", [True]),
            ("max_cache_len", 4),
            ("attention_backend", "paged-attn"),
        ]
        for key, value in changes:
            with self.subTest(key=key, value=value):
                c = copy.deepcopy(self.config)
                c["protocol"][key] = value
                with self.assertRaises(ValueError):
                    M.validate(c)
        self.config["unknown"] = 1
        with self.assertRaises(ValueError):
            M.validate(self.config)

    def test_aa_requires_same_artifact_and_fingerprint_excludes_comparison(self):
        c = copy.deepcopy(self.config)
        before = M.protocol_fingerprint(c)
        c["comparison"] = "aa"
        c["calibration"] = None
        with self.assertRaises(ValueError):
            M.validate(c)
        c["artifacts"]["candidate"] = copy.deepcopy(c["artifacts"]["baseline"])
        M.validate(c)
        self.assertEqual(before, M.protocol_fingerprint(c))
        c["protocol"]["requests_per_process"] += 1
        self.assertNotEqual(before, M.protocol_fingerprint(c))

    def test_ab_refuses_missing_failed_or_different_aa_before_launch(self):
        c = self.config
        entries = M.schedule(c)
        result = self.result()
        aa = {
            "status": "OBSERVATIONS_RECORDED",
            "comparison": "aa",
            "protocol_fingerprint": M.protocol_fingerprint(c),
            "artifact_wheel_sha256": {"baseline": "a" * 64, "candidate": "a" * 64},
            "data_exclusion_count": 0,
            "correctness_equal": True,
            "schedule": entries,
            "runs": [],
            "gpu_identity": result["gpu_identity"],
            "device_observations": [],
        }
        for entry in entries:
            item = copy.deepcopy(result)
            item.update(entry=entry, protocol_fingerprint=M.protocol_fingerprint(c))
            aa["runs"].append({"exit": 0, "pid": item["worker_pid"], "result": item})
            aa["device_observations"].append(
                {
                    "run_id": entry["run_id"],
                    "observations": [
                        {
                            "phase": f"pre_worker_idle_{i}",
                            "status": "OBSERVED",
                            "idle_required": True,
                            "allowed_pid": None,
                            "identity": result["gpu_identity"],
                            "selected_compute_processes": [],
                        }
                        for i in range(2)
                    ],
                }
            )
        path = Path(c["calibration"]["report"])

        def save(value):
            path.write_text(json.dumps(value))
            c["calibration"]["sha256"] = M.sha256_file(path)

        save(aa)
        M.verify_calibration(c)
        for edit in (
            lambda a: a.update(status="FAILED"),
            lambda a: a.update(protocol_fingerprint="wrong"),
            lambda a: a["runs"].pop(),
            lambda a: a["runs"][0].update(exit=1),
            lambda a: a["artifact_wheel_sha256"].update(baseline="b" * 64),
            lambda a: a.update(data_exclusion_count=1),
            lambda a: a["device_observations"].pop(),
            lambda a: a["device_observations"][0]["observations"].pop(),
        ):
            bad = copy.deepcopy(aa)
            edit(bad)
            save(bad)
            with self.assertRaises(ValueError):
                M.verify_calibration(c)
        save(aa)
        path.write_text("tampered")
        with mock.patch.object(M.subprocess, "Popen") as launch:
            with self.assertRaisesRegex(ValueError, "identity changed"):
                M.verify_calibration(c)
            launch.assert_not_called()

    def test_batch_inputs_are_full_sized_and_independent_per_request(self):
        class Core:
            int64, int32 = "int64", "int32"

            @staticmethod
            def from_list(value, dtype):
                return {"value": value, "dtype": dtype}

        for batch in (1, 3, 8):
            for prefix in (17, 128, 512):
                p = {
                    **self.config["protocol"],
                    "batch_size": batch,
                    "prompt_token_ids": list(range(prefix)),
                    "decode_tokens": 128,
                }
                prompt, args = M.request_inputs(Core, p)
                other, other_args = M.request_inputs(Core, p)
                self.assertEqual(len(prompt["value"]), batch)
                self.assertEqual(len(args), 129)
                self.assertEqual(
                    args[0]["input_offsets"]["value"],
                    [i * prefix for i in range(batch + 1)],
                )
                self.assertEqual(
                    args[-1]["past_kv_lengths"]["value"], [prefix + 127] * batch
                )
                self.assertEqual(
                    args[-1]["total_kv_lengths"]["value"], [prefix + 128] * batch
                )
                self.assertEqual(
                    args[-1]["position_ids"]["value"],
                    [[prefix + 127] for _ in range(batch)],
                )
                self.assertEqual(
                    args[-1]["cu_seqlens"]["value"],
                    [i * (prefix + 128) for i in range(batch + 1)],
                )
                prompt["value"][0][0] = -1
                args[-1]["position_ids"]["value"][0][0] = -1
                self.assertEqual(other["value"][0][0], 0)
                self.assertEqual(
                    other_args[-1]["position_ids"]["value"][0][0], prefix + 127
                )
                self.assertEqual(p["prompt_token_ids"][0], 0)
                if batch > 1:
                    self.assertEqual(prompt["value"][1][0], 0)

    def test_tp_and_visible_device_mismatch_rejected(self):
        for devices in ("1,1", "0", "0,1,2", "all", "1, 2"):
            self.config["runtime"]["visible_devices"] = devices
            with self.assertRaises(ValueError):
                M.validate(self.config)

    def test_positional_capacity_and_fixture_execution_domain_not_silently_changed(
        self,
    ):
        model = {
            "model_type": "llama",
            "max_position_embeddings": 512,
            "vocab_size": 512,
        }
        p = {
            **self.config["protocol"],
            "prompt_token_ids": list(range(128)),
            "decode_tokens": 128,
        }
        policy = {
            "cache": "static",
            "attention_backend": "default",
            "mamba_state_indices": False,
            "full_logits": True,
            "media": "none_text_only",
            "kv_cache_dtype": None,
        }
        M.validate_model_domain(model, p, {"execution": policy})
        p["prompt_token_ids"] = [1] * 512
        p["max_cache_len"] = 4096
        with self.assertRaisesRegex(ValueError, "positional capacity"):
            M.validate_model_domain(model, p, {"execution": policy})
        M.validate_model_domain(
            {**model, "max_position_embeddings": 1024}, p, {"execution": policy}
        )
        p["prompt_token_ids"] = [1] * 17
        for key, value in (
            ("cache", "paged"),
            ("attention_backend", "flash-attn"),
            ("mamba_state_indices", True),
            ("media", "pixels"),
            ("kv_cache_dtype", "int8"),
        ):
            with (
                self.subTest(key=key),
                self.assertRaisesRegex(ValueError, "no implicit conversion"),
            ):
                M.validate_model_domain(model, p, {"execution": {**policy, key: value}})

    def test_measured_loop_only_three_boundaries_no_readback_or_log(self):
        events = []

        class Token:
            def __init__(self, index):
                self.index = index

            def view(self, shape):
                events.append(("view", self.index, shape))
                return self

            def to_numpy(self):
                raise AssertionError("readback inside measured function")

        class Engine:
            def forward_raw(self, *, input_ids, step):
                events.append(("forward", step, input_ids))
                return {
                    "output_ids": Token(step),
                    "execution_report": {"mode": "eager"},
                }

        ticks = iter([100, 250, 900])
        prompt = object()
        output = io.StringIO()
        with (
            redirect_stdout(output),
            mock.patch.object(
                M.subprocess,
                "run",
                side_effect=AssertionError("device query inside timing"),
            ),
        ):
            durations, ids, graphs = M.timed_request(
                Engine(),
                prompt,
                [{"step": i} for i in range(5)],
                lambda: events.append(("sync",)),
                clock=lambda: next(ticks),
                batch_size=8,
            )
        self.assertEqual(
            durations, {"prefill_ns": 150, "decode_ns": 650, "request_ns": 800}
        )
        self.assertEqual(output.getvalue(), "")
        self.assertEqual(sum(e[0] == "sync" for e in events), 3)
        self.assertEqual([e[2] for e in events if e[0] == "view"], [[8, 1]] * 4)
        self.assertEqual([e[1] for e in events if e[0] == "forward"], list(range(5)))
        self.assertEqual(len(ids), len(graphs))
        first_sync, second_sync, last_sync = [
            i for i, e in enumerate(events) if e[0] == "sync"
        ]
        self.assertEqual(first_sync, 0)
        self.assertEqual(second_sync, 2)
        self.assertEqual(last_sync, len(events) - 1)

    def test_forward_exception_is_not_retried_or_fallback(self):
        calls = []

        class Engine:
            def forward_raw(self, **args):
                calls.append(args)
                raise RuntimeError("native sentinel")

        with self.assertRaisesRegex(RuntimeError, "native sentinel"):
            M.timed_request(Engine(), object(), [{}] * 3, lambda: None)
        self.assertEqual(len(calls), 1)

    def test_graph_flag_and_zero_segments_do_not_qualify_hardware(self):
        for bad in (
            {"mode": "host_replay", "device_graph_segments": 0},
            {"mode": "device_graph", "device_graph_segments": 0},
            {"mode": "device_graph", "device_graph_segments": True},
        ):
            with self.assertRaises(ValueError):
                M.graph_records([{"mode": "eager"}, bad], True)
        M.graph_records(
            [{"mode": "eager"}, {"mode": "mixed_graph", "device_graph_segments": 1}],
            True,
        )
        with self.assertRaises(ValueError):
            M.graph_records([{"mode": "eager"}, {"mode": "host_replay"}], False)

    def result(self):
        p = self.config["protocol"]
        entry = M.schedule(self.config)[0]
        tokens = [[17] * p["batch_size"] for _ in range(p["decode_tokens"] + 1)]
        phases = [("first", 0), ("warmup", 0)] + [
            ("stable_reset_request", i) for i in range(3)
        ]
        result = {
            "status": "OBSERVATIONS_RECORDED",
            "entry": entry,
            "protocol_fingerprint": "fingerprint",
            "engine_prepare_ns": 100,
            "load_finalize_initial_graph_ns": 200,
            "worker_pid": 123,
            "process_identity": {
                "local_pid": 123,
                "procfs_pid": 123,
                "namespace_pids": [123],
                "pid_namespace": self.config["runtime"]["pid_namespace"]["namespace"],
                "nvml_mapping": "direct_local_pid",
                "allowed_nvml_pid": 123,
            },
            "pid_namespace_proof": copy.deepcopy(
                self.config["runtime"]["pid_namespace"]
            ),
            "gpu_identity": {
                "1": {"uuid": "GPU-test", "pci_bus_id": "00000000:01:00.0"}
            },
            "device_observations": [
                {
                    "phase": phase,
                    "status": "OBSERVED",
                    "idle_required": False,
                    "allowed_pid": 123,
                    "identity": {
                        "1": {"uuid": "GPU-test", "pci_bus_id": "00000000:01:00.0"}
                    },
                }
                for phase in ("loaded", "finished")
            ],
            "correctness": {
                "token_ids": tokens,
                "per_step_float32_logits_sha256": ["a" * 64] * 3,
                "full_logits_checked_outside_timing": True,
                "greedy": True,
            },
            "samples": [
                {
                    "phase": phase,
                    "index": i,
                    "prefill_ns": 10,
                    "decode_ns": 20,
                    "request_ns": 30,
                    "reset_and_recompile_ns": 0 if phase == "first" else 10,
                    "token_ids": copy.deepcopy(tokens),
                    "execution_reports": [{"mode": "eager"}] * 3,
                }
                for phase, i in phases
            ],
        }
        result["process_identity_after"] = copy.deepcopy(result["process_identity"])
        return result

    @staticmethod
    def gpu_reply(stdout, code=0, stderr=""):
        return M.subprocess.CompletedProcess([], code, stdout.encode(), stderr.encode())

    def test_device_idle_two_samples_and_optional_telemetry_outside_timing(self):
        base = "1, GPU-first, 00000000:01:00.0, 100, 0\n2, GPU-second, 00000000:02:00.0, 100, 0\n"
        telemetry = "1, 35, 1410, 1215, 60.1, 400\n2, 36, 1410, 1215, 61.2, 400\n"
        replies = [
            self.gpu_reply(base),
            self.gpu_reply(""),
            self.gpu_reply(telemetry),
        ] * 2
        records = []
        with (
            mock.patch.object(M.subprocess, "run", side_effect=replies) as query,
            mock.patch.object(M.time, "sleep") as sleep,
        ):
            identity = M.idle_devices("1,2", None, records)
        self.assertEqual(set(identity), {"1", "2"})
        self.assertEqual(
            [r["phase"] for r in records], ["pre_worker_idle_0", "pre_worker_idle_1"]
        )
        self.assertTrue(
            all(r["status"] == "OBSERVED" and r["idle_required"] for r in records)
        )
        self.assertEqual(sleep.call_args_list, [mock.call(2), mock.call(2)])
        self.assertEqual(query.call_count, 6)
        for call in query.call_args_list:
            self.assertEqual(call.args[0][:3], ["/usr/bin/nvidia-smi", "-i", "1,2"])
            self.assertIn("--query-", call.args[0][3])
        self.assertEqual(records[0]["telemetry"]["status"], "AVAILABLE")
        self.assertEqual(
            records[0]["telemetry"]["devices"]["1"]["power.draw"]["value"], 60.1
        )

    def test_device_busy_unknown_or_changed_identity_stops_before_worker(self):
        expected = {"1": {"uuid": "GPU-original", "pci_bus_id": "00000000:01:00.0"}}
        for row in (
            "1, GPU-original, 00000000:01:00.0, 100, 1\n",
            "1, GPU-original, 00000000:01:00.0, 300, 0\n",
            "1, GPU-original, 00000000:01:00.0, N/A, 0\n",
            "1, GPU-different, 00000000:01:00.0, 100, 0\n",
        ):
            records = []
            with (
                self.subTest(row=row),
                mock.patch.object(
                    M.subprocess, "run", return_value=self.gpu_reply(row)
                ),
                mock.patch.object(M.subprocess, "Popen") as launch,
            ):
                with self.assertRaises(ValueError):
                    M.observe_devices("1", expected, None, "pre_worker_idle_0", records)
                launch.assert_not_called()
            self.assertEqual(records[0]["status"], "REJECTED")
            self.assertIn("error", records[0])

    def test_foreign_compute_pid_rejected_even_when_utilization_zero(self):
        gpu = self.gpu_reply("1, GPU-one, 00000000:01:00.0, 100, 0\n")
        for allowed, processes in (
            (None, "GPU-one, 321, foreign\n"),
            (123, "GPU-one, 123, self\nGPU-one, 321, foreign\n"),
            (123, ""),
            (123, "GPU-one, N/A, hidden\n"),
        ):
            records = []
            with (
                self.subTest(allowed=allowed, processes=processes),
                mock.patch.object(
                    M.subprocess, "run", side_effect=[gpu, self.gpu_reply(processes)]
                ),
            ):
                with self.assertRaises(ValueError):
                    M.observe_devices("1", None, allowed, "loaded", records)
            self.assertEqual(records[0]["status"], "REJECTED")

    def test_worker_owned_devices_allow_busy_self_but_mark_unavailable_telemetry(self):
        gpu = self.gpu_reply("1, GPU-one, 00000000:01:00.0, 30000, 65\n")
        apps = self.gpu_reply("GPU-one, 123, own-worker\n")
        for telemetry, status in (
            (self.gpu_reply("", 1, "unsupported field"), "UNAVAILABLE"),
            (self.gpu_reply("1, N/A, 1410, 1215, 200, 400\n"), "PARTIAL"),
        ):
            records = []
            with mock.patch.object(
                M.subprocess, "run", side_effect=[gpu, apps, telemetry]
            ):
                M.observe_devices("1", None, 123, "loaded", records)
            self.assertEqual(records[0]["status"], "OBSERVED")
            self.assertEqual(records[0]["telemetry"]["status"], status)
            self.assertIn("no reservation", records[0]["scope"])
            self.assertFalse(records[0]["idle_required"])

    def test_worker_report_cannot_omit_or_change_device_ownership_scope(self):
        for edit in (
            lambda r: r["device_observations"].pop(),
            lambda r: r["device_observations"][0].update(allowed_pid=999),
            lambda r: r["device_observations"][0].update(idle_required=True),
            lambda r: r["device_observations"][1].update(status="REJECTED"),
            lambda r: r["device_observations"][1].update(identity={}),
        ):
            result = self.result()
            edit(result)
            with self.assertRaises(ValueError):
                M.check_worker_report(
                    result, self.config["protocol"], result["entry"], "fingerprint"
                )

    def test_required_device_query_failure_is_not_optional_telemetry(self):
        for reply in (
            self.gpu_reply("", 1, "driver failure"),
            self.gpu_reply(""),
            self.gpu_reply(
                "1, GPU-a, 00000000:01:00.0, 100, 0\n1, GPU-a, 00000000:01:00.0, 100, 0\n"
            ),
        ):
            records = []
            with mock.patch.object(M.subprocess, "run", return_value=reply):
                with self.assertRaises(ValueError):
                    M.observe_devices("1,2", None, None, "pre_worker_idle_0", records)
            self.assertEqual(records[0]["status"], "REJECTED")
            self.assertEqual(len(records[0]["commands"]), 1)

    def test_proc_namespace_chain_is_evidence_not_an_nvml_allowlist(self):
        local = M.parse_process_identity(
            "Name:\tpython\nPid:\t123\nTgid:\t123\nNSpid:\t123\n",
            "pid:[4026531836]",
            123,
        )
        nested = M.parse_process_identity(
            "Pid:\t30123\nTgid:\t30123\nNSpid:\t30123 5123 123\n",
            "pid:[4026532888]",
            123,
        )
        self.assertEqual(local["namespace_pids"], [123])
        self.assertEqual(nested["namespace_pids"], [30123, 5123, 123])
        self.assertEqual(nested["procfs_pid"], 30123)
        self.assertEqual(nested["nvml_mapping"], "UNRESOLVED")
        for status, ns, pid in (
            ("Pid: 123\nTgid: 123\n", "pid:[1]", 123),
            ("Pid: 123\nTgid: 123\nNSpid: 999\n", "pid:[1]", 123),
            ("Pid: 123\nTgid: 123\nNSpid: 123\nNSpid: 123\n", "pid:[1]", 123),
            ("Pid: 123\nTgid: 123\nNSpid: 123\n", "unknown", 123),
        ):
            with self.assertRaises(ValueError):
                M.parse_process_identity(status, ns, pid)

    def test_certified_direct_pid_mapping_rejects_other_namespace_or_host_pid_guess(
        self,
    ):
        policy = self.config["runtime"]["pid_namespace"]
        evidence = {
            "pid": 123,
            "pid_namespace": policy["namespace"],
            "status": {
                "Pid:": "Pid:\t123",
                "Tgid:": "Tgid:\t123",
                "NSpid:": "NSpid:\t123",
            },
            "compute_processes": "GPU-probe, 123, /locked/python\n",
        }
        certified = M.validate_pid_evidence(evidence, policy, "/locked/python")
        own = M.parse_process_identity(
            "Pid: 456\nTgid: 456\nNSpid: 456\n", policy["namespace"], 456
        )
        resolved = M.verify_worker_namespace(own, certified)
        self.assertEqual(resolved["allowed_nvml_pid"], 456)
        for edit in (
            lambda e: e.update(compute_processes="GPU-probe, 999, /locked/python\n"),
            lambda e: e.update(compute_processes="GPU-probe, 123, /wrong/python\n"),
            lambda e: e.update(pid_namespace="pid:[999]"),
        ):
            bad = copy.deepcopy(evidence)
            edit(bad)
            with self.assertRaises(ValueError):
                M.validate_pid_evidence(bad, policy, "/locked/python")
        for bad in (
            {**own, "pid_namespace": "pid:[999]"},
            {**own, "namespace_pids": [100456, 456]},
        ):
            with self.assertRaisesRegex(ValueError, "OWNER_NAMESPACE_UNRESOLVED"):
                M.verify_worker_namespace(bad, certified)
        # Even a real namespace chain is not a license to accept its outer PID.
        nested = copy.deepcopy(evidence)
        nested["status"] = {
            "Pid:": "Pid: 30123",
            "Tgid:": "Tgid: 30123",
            "NSpid:": "NSpid: 30123 123",
        }
        nested["compute_processes"] = "GPU-probe, 30123, /locked/python\n"
        with self.assertRaisesRegex(ValueError, "direct_local_pid"):
            M.validate_pid_evidence(nested, policy, "/locked/python")

    def test_pid_probe_and_query_binary_hash_are_both_required(self):
        policy = self.config["runtime"]["pid_namespace"]
        Path(policy["probe_stdout"]).write_text("{}")
        for digests, error in (
            (["bad"], "metrology bytes"),
            ([policy["probe_stdout_sha256"], "bad"], "query executable"),
        ):
            with mock.patch.object(M, "sha256_file", side_effect=digests):
                with self.assertRaisesRegex(ValueError, error):
                    M.verify_pid_evidence(self.config["runtime"], "/locked/python")

    def test_ratios_include_setup_cold_stable_and_reset_without_deleting_spikes(self):
        group = []
        for entry in M.schedule(self.config)[:4]:
            result = self.result()
            if entry["label"] == "candidate":
                result["engine_prepare_ns"] *= 2
                result["load_finalize_initial_graph_ns"] *= 3
                for sample in result["samples"]:
                    for metric in (
                        "prefill_ns",
                        "decode_ns",
                        "request_ns",
                        "reset_and_recompile_ns",
                    ):
                        sample[metric] *= 2
            group.append({**entry, "result": result})
        ratios = M.block_ratios(group)["candidate_over_baseline"]
        self.assertEqual(len(ratios), 9)
        self.assertAlmostEqual(ratios["load_finalize_initial_graph_ns"], 3)
        for metric, ratio in ratios.items():
            if metric != "load_finalize_initial_graph_ns":
                self.assertAlmostEqual(ratio, 2)
        group[1]["result"]["samples"][-1]["request_ns"] *= 1000000
        self.assertGreater(
            M.block_ratios(group)["candidate_over_baseline"][
                "stable_reset_request.request_ns"
            ],
            2,
        )
        with self.assertRaisesRegex(ValueError, "incomplete ABBA"):
            M.block_ratios(group[:-1])

    def test_raw_spike_kept_and_missing_or_duplicate_samples_fail(self):
        result = self.result()
        result["samples"][-1].update(prefill_ns=1000000, request_ns=1000020)
        M.check_worker_report(
            result, self.config["protocol"], result["entry"], "fingerprint"
        )
        for edit in (
            lambda r: r["samples"].pop(),
            lambda r: r["samples"].append(r["samples"][-1]),
            lambda r: r["samples"][0].update(prefill_ns=0),
            lambda r: r["samples"][0].update(request_ns=31),
            lambda r: r["samples"][0]["token_ids"][0].pop(),
        ):
            bad = self.result()
            edit(bad)
            with self.assertRaises(ValueError):
                M.check_worker_report(
                    bad, self.config["protocol"], bad["entry"], "fingerprint"
                )

    def make_wheel(self):
        data = {
            "infinilm/infer_engine.py": b"fixed test API\n",
            "infinilm/__init__.py": b"",
            "infinilm-0.1.dist-info/RECORD": b"wheel-record",
            **{
                "infinilm/_lib/" + n: n.encode()
                for n in ["libinfiniops.so", "libinfinirt.so", "libinfiniccl.so"]
            },
        }
        path = self.root / "fixture.whl"
        with zipfile.ZipFile(path, "w") as archive:
            for name, content in data.items():
                archive.writestr(name, content)
        report = self.root / "build.json"
        report.write_text(
            json.dumps(
                {
                    "wheel": {
                        "native_files": {
                            n: hashlib.sha256(d).hexdigest()
                            for n, d in data.items()
                            if n.endswith(".so")
                        }
                    }
                }
            )
        )
        return {
            "wheel": str(path),
            "build_report": str(report),
            "installed_root": None,
        }, data

    def test_extracted_and_pip_wheels_verify_original_bytes(self):
        a, data = self.make_wheel()
        digest = hashlib.sha256(data["infinilm/infer_engine.py"]).hexdigest()
        with mock.patch.object(M, "LM_API_HASH", digest):
            manifest = M.extract_wheel(a, self.root / "extracted")
            M.verify_wheel_tree(self.root / "extracted", manifest)
            a["installed_root"] = str(self.root / "extracted")
            (self.root / "extracted/infinilm-0.1.dist-info/RECORD").write_text(
                "pip-record"
            )
            (self.root / "extracted/infinilm-0.1.dist-info/INSTALLER").write_text("pip")
            manifest = M.extract_wheel(a, self.root / "unused")
            M.verify_wheel_tree(self.root / "extracted", manifest)
            (self.root / "extracted/infinilm/unexpected.py").write_text("injected")
            with self.assertRaisesRegex(ValueError, "unexpected"):
                M.verify_wheel_tree(self.root / "extracted", manifest)

    def test_wrong_fixed_api_or_native_bytes_rejected(self):
        a, data = self.make_wheel()
        with self.assertRaisesRegex(ValueError, "public LM API"):
            M.extract_wheel(a, self.root / "wrong-api")
        with mock.patch.object(
            M,
            "LM_API_HASH",
            hashlib.sha256(data["infinilm/infer_engine.py"]).hexdigest(),
        ):
            manifest = M.extract_wheel(a, self.root / "ok")
        (self.root / "ok/infinilm/_lib/libinfiniops.so").write_bytes(b"different")
        with self.assertRaises(ValueError):
            M.verify_wheel_tree(self.root / "ok", manifest)

    def test_invalid_wheel_path_and_symlink_rejected(self):
        for index, name in enumerate(("../escape", "/absolute", "symlink")):
            path = self.root / f"bad{index}.whl"
            with zipfile.ZipFile(path, "w") as z:
                info = zipfile.ZipInfo(name)
                if name == "symlink":
                    info.external_attr = 0o120777 << 16
                z.writestr(info, b"x")
            with self.assertRaises(ValueError):
                M.extract_wheel(
                    {"wheel": str(path), "installed_root": None},
                    self.root / f"bad-{index}",
                )

    def test_existing_evidence_never_overwritten(self):
        path = self.root / "report.json"
        M.write_new(path, {"status": "FAILED"})
        with self.assertRaises(FileExistsError):
            M.write_new(path, {"status": "OBSERVATIONS_RECORDED"})
        self.assertEqual(json.loads(path.read_text())["status"], "FAILED")


if __name__ == "__main__":
    unittest.main()
