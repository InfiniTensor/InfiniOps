#!/usr/bin/env python3
"""Offline descriptive comparison of immutable benchmark_lm.py AA/AB bundles.

Manifest v1: {"schema_version": 1, "sessions": [{"profile": "name",
"session": "collection-1", "runner": "frozen/benchmark_lm.py",
"aa": "aa-output-directory", "ab": "ab-output-directory"}]}.
Paths are local to this reader, relative to the manifest or absolute. Original
Linux paths in collection configs are identities, never opened or executed.
Each directory must retain config/report/wheel-manifests, worker JSON and logs.
No confidence interval, noise subtraction, significance or release PASS is
produced. Thirty complete ABBA blocks across three distinct collections are a
minimum evidence-count check, not a sufficient performance qualification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys

ORDER = ("baseline", "candidate", "candidate", "baseline")
SETUP = ("engine_prepare_ns", "load_finalize_initial_graph_ns")
TIMINGS = ("prefill_ns", "decode_ns", "request_ns")
METRICS = (
    SETUP
    + tuple("first." + m for m in TIMINGS)
    + tuple("stable_reset_request." + m for m in (*TIMINGS, "reset_and_recompile_ns"))
)
MIN_BLOCKS, MIN_SESSIONS = 30, 3


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def pairs(items):
    result = {}
    for key, value in items:
        require(key not in result, "duplicate JSON key: " + key)
        result[key] = value
    return result


def read_json(path):
    def constant(value):
        raise ValueError("nonfinite JSON constant: " + value)

    return json.loads(
        Path(path).read_text(encoding="utf-8"),
        object_pairs_hook=pairs,
        parse_constant=constant,
    )


def sha(value, label):
    require(
        isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value),
        label + ": invalid SHA256",
    )
    return value


def integer(value, lower, label):
    require(type(value) is int and value >= lower, label + ": invalid integer")
    return value


def geomean(values):
    require(
        bool(values)
        and all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in values),
        "nonpositive/nonfinite observations",
    )
    return math.exp(statistics.mean(math.log(x) for x in values))


def expected_schedule(protocol):
    return [
        dict(
            block=block,
            position=position,
            label=label,
            run_id=f"block-{block:03d}-{position}-{label}",
        )
        for block in range(protocol["blocks"])
        for position, label in enumerate(ORDER)
    ]


def validate_protocol(config):
    require(
        type(config.get("schema_version")) is int and config["schema_version"] == 1,
        "unsupported benchmark config schema",
    )
    p, runtime = config["protocol"], config["runtime"]
    for key in (
        "blocks",
        "requests_per_process",
        "warmup_requests",
        "batch_size",
        "decode_tokens",
        "max_cache_len",
    ):
        integer(p.get(key), 1, "protocol." + key)
    require(
        isinstance(p.get("prompt_token_ids"), list)
        and p["prompt_token_ids"]
        and all(type(v) is int and v >= 0 for v in p["prompt_token_ids"]),
        "invalid prompt IDs",
    )
    require(
        type(p.get("graph")) is bool and p.get("attention_backend") == "default",
        "unsupported Graph/attention protocol",
    )
    require(
        len(p["prompt_token_ids"]) + p["decode_tokens"] <= p["max_cache_len"],
        "request exceeds cache capacity",
    )
    tp = integer(runtime.get("tensor_parallel_size"), 1, "TP")
    visible = runtime.get("visible_devices")
    require(
        isinstance(visible, str) and re.fullmatch(r"[0-9]+(?:,[0-9]+)*", visible),
        "missing explicit physical devices",
    )
    require(
        len(visible.split(",")) == len(set(visible.split(","))) == tp,
        "physical devices/TP differ",
    )
    for value in (
        runtime["nccl_sha256"],
        config["model"]["lock_sha256"],
        config["environment_lock_sha256"],
    ):
        sha(value, "config identity")
    return p


def device_observations(records, identity, phases, pid):
    require(isinstance(identity, dict) and identity, "missing GPU identity")
    uuids = [item.get("uuid") for item in identity.values()]
    require(
        all(isinstance(u, str) and u.startswith("GPU-") for u in uuids)
        and len(set(uuids)) == len(uuids),
        "invalid GPU UUID identities",
    )
    require(
        isinstance(records, list) and [r.get("phase") for r in records] == phases,
        "device observation phases differ",
    )
    for record in records:
        require(
            record.get("status") == "OBSERVED"
            and record.get("identity") == identity
            and record.get("idle_required") is (pid is None)
            and record.get("allowed_pid") == pid,
            "device admission/ownership failed",
        )
        processes = record.get("selected_compute_processes")
        require(isinstance(processes, list), "missing selected compute processes")
        wanted = set() if pid is None else {(u, pid) for u in uuids}
        actual = {(p.get("uuid"), p.get("pid")) for p in processes}
        require(
            actual == wanted and len(processes) == len(wanted),
            "foreign/missing device ownership",
        )


def process_namespace(result, runtime, pid):
    policy = runtime.get("pid_namespace", {})
    require(
        set(policy)
        == {
            "strategy",
            "namespace",
            "nvidia_smi_sha256",
            "probe_stdout",
            "probe_stdout_sha256",
            "probe_script_sha256",
        }
        and policy["strategy"] == "direct_local_pid"
        and re.fullmatch(r"pid:\[[0-9]+\]", policy["namespace"]) is not None,
        "unresolved PID namespace proof",
    )
    for key in ("nvidia_smi_sha256", "probe_stdout_sha256", "probe_script_sha256"):
        sha(policy[key], key)
    require(
        result.get("pid_namespace_proof") == policy,
        "worker PID proof differs from frozen runtime",
    )
    identity = result.get("process_identity", {})
    chain = identity.get("namespace_pids", [])
    require(
        chain
        and all(type(p) is int and p > 0 for p in chain)
        and chain[-1]
        == identity.get("local_pid")
        == identity.get("allowed_nvml_pid")
        == pid
        and chain[0] == identity.get("procfs_pid")
        and identity.get("pid_namespace") == policy["namespace"]
        and identity.get("nvml_mapping") == "direct_local_pid",
        "worker PID namespace mapping differs",
    )
    require(
        result.get("process_identity_after") == identity, "worker PID namespace changed"
    )


def project_identity(result, wheel):
    before, after = result["loaded_before"], result["loaded_after"]
    require(before["project"] == after["project"], "loaded project identity changed")
    native = wheel["native_files"]
    require(
        native and set(before["project"]) == set(native),
        "loaded project inventory differs",
    )
    for relative, expected in native.items():
        sha(expected, "native file")
        item = before["project"][relative]
        require(
            item.get("sha256") == expected
            and item.get("path") == wheel["root"].rstrip("/") + "/" + relative,
            "loaded project differs from wheel provenance",
        )
    require(
        before["mapped_elf_files"]
        and all(
            after["mapped_elf_files"].get(path) == expected
            for path, expected in before["mapped_elf_files"].items()
        ),
        "mapped ELF drift",
    )
    system = after["system_runtime_identity"]
    require(isinstance(system, dict) and system, "missing system runtime identity")
    for expected in system.values():
        sha(expected, "system runtime")
    return system


def worker_values(result, protocol, entry, fingerprint):
    require(
        result.get("status") == "OBSERVATIONS_RECORDED"
        and result.get("entry") == entry
        and result.get("protocol_fingerprint") == fingerprint,
        "worker entry/status/protocol differs",
    )
    output = {m: integer(result.get(m), 1, m) for m in SETUP}
    phases = (
        [("first", 0)]
        + [("warmup", i) for i in range(protocol["warmup_requests"])]
        + [("stable_reset_request", i) for i in range(protocol["requests_per_process"])]
    )
    samples = result.get("samples", [])
    require(
        [(s.get("phase"), s.get("index")) for s in samples] == phases,
        "missing/duplicate/reordered first/warmup/stable observations",
    )
    correctness = result.get("correctness", {})
    steps = protocol["decode_tokens"] + 1
    require(
        correctness.get("full_logits_checked_outside_timing") is True
        and correctness.get("greedy") is True,
        "missing untimed full-logit/greedy validation",
    )
    tokens = correctness.get("token_ids", [])
    require(
        len(tokens) == steps
        and all(
            isinstance(row, list)
            and len(row) == protocol["batch_size"]
            and all(type(v) is int and v >= 0 for v in row)
            for row in tokens
        ),
        "validation token shape differs",
    )
    hashes = correctness.get("per_step_float32_logits_sha256", [])
    require(len(hashes) == steps, "missing per-step full logits")
    for value in hashes:
        sha(value, "full logits")
    collected = {m: [] for m in METRICS if m not in SETUP}
    for sample in samples:
        for metric in TIMINGS:
            integer(sample.get(metric), 1, metric)
        require(
            sample["request_ns"] == sample["prefill_ns"] + sample["decode_ns"],
            "request interval does not equal prefill+decode",
        )
        require(sample.get("token_ids") == tokens, "timed token trace differs")
        first = sample["phase"] == "first"
        reset = integer(
            sample.get("reset_and_recompile_ns"), 0 if first else 1, "reset"
        )
        require(not first or reset == 0, "first request cannot include reset")
        graphs = sample.get("execution_reports", [])
        require(len(graphs) == steps, "missing execution telemetry")
        if protocol["graph"]:
            require(
                all(
                    g.get("mode") in ("device_graph", "mixed_graph")
                    and type(g.get("device_graph_segments")) is int
                    and g["device_graph_segments"] > 0
                    for g in graphs[1:]
                ),
                "requested Graph lacks hardware decode segments",
            )
        else:
            require(all(g.get("mode") == "eager" for g in graphs), "eager mode changed")
        if sample["phase"] == "warmup":
            continue  # Retained and checked, never treated as extra independent samples.
        for metric in TIMINGS + (() if first else ("reset_and_recompile_ns",)):
            collected[sample["phase"] + "." + metric].append(sample[metric])
    output.update({metric: geomean(values) for metric, values in collected.items()})
    return output


def read_collection(directory, runner_sha256):
    directory = Path(directory).resolve()
    config = read_json(directory / "config.json")
    report = read_json(directory / "report.json")
    wheels = read_json(directory / "wheel-manifests.json")
    p = validate_protocol(config)
    comparison = config["comparison"]
    require(
        comparison in ("aa", "ab") and report.get("comparison") == comparison,
        "comparison differs",
    )
    fingerprint = hashlib.sha256(
        canonical(
            {
                "protocol": p,
                "runtime": config["runtime"],
                "model_lock_sha256": config["model"]["lock_sha256"],
                "environment_lock_sha256": config["environment_lock_sha256"],
                "runner_sha256": runner_sha256,
            }
        )
    ).hexdigest()
    require(
        report.get("protocol_fingerprint") == fingerprint,
        "protocol/runner fingerprint differs",
    )
    require(
        report.get("status") == "OBSERVATIONS_RECORDED"
        and report.get("correctness_equal") is True
        and report.get("data_exclusion_count") == 0,
        "failed/incomplete/excluded collection",
    )
    require(
        report.get("inputs_before")
        and report.get("inputs_before") == report.get("inputs_after"),
        "input guards missing or changed",
    )
    wheel_hashes = {
        k: sha(a["wheel_sha256"], "wheel") for k, a in config["artifacts"].items()
    }
    require(
        set(wheel_hashes) == set(ORDER)
        and report.get("artifact_wheel_sha256") == wheel_hashes,
        "artifact wheel identity differs",
    )
    require(
        (wheel_hashes["baseline"] == wheel_hashes["candidate"]) == (comparison == "aa"),
        "AA/AB wheel identity invalid",
    )
    require(set(wheels) == set(ORDER), "wheel manifests incomplete")
    for wheel in wheels.values():
        require(
            isinstance(wheel.get("files"), dict) and wheel["files"],
            "wheel file inventory missing",
        )
        require(
            wheel.get("native_files")
            == {n: h for n, h in wheel["files"].items() if n.endswith(".so")},
            "native wheel inventory differs",
        )
        require(
            {
                "infinilm/_lib/" + n
                for n in ("libinfiniops.so", "libinfinirt.so", "libinfiniccl.so")
            }
            <= set(wheel["native_files"]),
            "wheel runtime incomplete",
        )
        encoded_files = json.dumps(
            wheel["files"], sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
        require(
            hashlib.sha256(encoded_files).hexdigest() == wheel["manifest_sha256"],
            "wheel manifest digest differs",
        )
    schedule = expected_schedule(p)
    require(
        report.get("schedule") == schedule
        and len(report.get("runs", [])) == len(schedule),
        "incomplete/duplicate ABBA schedule",
    )
    gpu = report.get("gpu_identity")
    admissions = report.get("device_observations")
    gated = gpu is not None or admissions is not None
    if gated:
        require(
            isinstance(admissions, list) and len(admissions) == len(schedule),
            "device gates incomplete",
        )
        require(
            set(gpu) == set(config["runtime"]["visible_devices"].split(",")),
            "GPU ordinal set differs",
        )
    processes, reference, system, host = [], None, None, None
    workers = []
    for index, (entry, run) in enumerate(zip(schedule, report["runs"])):
        require(
            all(run.get(k) == v for k, v in entry.items()) and run.get("exit") == 0,
            "worker process failed or reordered",
        )
        base = directory / entry["run_id"]
        worker_hash = digest(base / "worker-report.json")
        require(
            worker_hash == run.get("report_sha256")
            and digest(base / "process.log") == run.get("log_sha256"),
            "worker/log byte identity differs",
        )
        result = read_json(base / "worker-report.json")
        require(
            result == run.get("result"), "embedded worker report differs from original"
        )
        values = worker_values(result, p, entry, fingerprint)
        require(
            digest(base / "validation-final-logits.npy")
            == result.get("validation_final_logits_sha256"),
            "final validation array byte identity differs",
        )
        current_system = project_identity(result, wheels[entry["label"]])
        current_host = {
            "host_uname": result.get("host_uname"),
            "cpu_affinity": result.get("cpu_affinity"),
        }
        require(
            current_host["host_uname"] and current_host["cpu_affinity"],
            "host/affinity missing",
        )
        if reference is None:
            reference, system, host = (
                result["correctness"],
                current_system,
                current_host,
            )
        require(
            result["correctness"] == reference, "raw paired tokens/full logits differ"
        )
        require(
            current_system == system and current_host == host,
            "paired runtime/host/affinity differs",
        )
        if gated:
            pid = integer(result.get("worker_pid"), 1, "worker PID")
            process_namespace(result, config["runtime"], pid)
            require(
                run.get("pid") == pid and result.get("gpu_identity") == gpu,
                "worker GPU/PID drift",
            )
            admission = admissions[index]
            require(
                admission.get("run_id") == entry["run_id"],
                "device admission entry differs",
            )
            device_observations(
                admission.get("observations"),
                gpu,
                ["pre_worker_idle_0", "pre_worker_idle_1"],
                None,
            )
            device_observations(
                result.get("device_observations"), gpu, ["loaded", "finished"], pid
            )
        processes.append(
            {
                **entry,
                "worker_report_sha256": worker_hash,
                "pid": run.get("pid"),
                "per_process_ns": values,
                "process_identity": result.get("process_identity"),
                "process_identity_after": result.get("process_identity_after"),
                "pid_namespace_proof": result.get("pid_namespace_proof"),
                "first_requests": 1,
                "warmup_requests": p["warmup_requests"],
                "stable_requests": p["requests_per_process"],
                "device_observations": result.get("device_observations"),
            }
        )
        workers.append(worker_hash)
    blocks = []
    for block in range(p["blocks"]):
        group = processes[block * 4 : (block + 1) * 4]
        values = {
            label: {
                m: geomean(
                    [x["per_process_ns"][m] for x in group if x["label"] == label]
                )
                for m in METRICS
            }
            for label in ("baseline", "candidate")
        }
        blocks.append(
            {
                "block": block,
                "process_run_ids": [x["run_id"] for x in group],
                "baseline_ns": values["baseline"],
                "candidate_ns": values["candidate"],
                "candidate_over_baseline": {
                    m: values["candidate"][m] / values["baseline"][m] for m in METRICS
                },
            }
        )
    reported = report.get("raw_block_ratios")
    reported_matches = (
        isinstance(reported, list)
        and len(reported) == len(blocks)
        and all(
            item.get("block") == expected["block"]
            and set(item.get("candidate_over_baseline", {})) == set(METRICS)
            and all(
                type(item["candidate_over_baseline"][m]) in (int, float)
                and math.isclose(
                    item["candidate_over_baseline"][m],
                    expected["candidate_over_baseline"][m],
                    rel_tol=1e-12,
                    abs_tol=0,
                )
                for m in METRICS
            )
            for item, expected in zip(reported or [], blocks)
        )
    )
    return {
        "directory": str(directory),
        "report_sha256": digest(directory / "report.json"),
        "config_sha256": digest(directory / "config.json"),
        "config": config,
        "protocol_fingerprint": fingerprint,
        "comparison": comparison,
        "artifact_wheel_sha256": wheel_hashes,
        "wheel_manifests": wheels,
        "original_status": report["status"],
        "inputs_guard": report["inputs_before"],
        "correctness": reference,
        "system_runtime_identity": system,
        "host": host,
        "gpu_identity": gpu,
        "device_observations": admissions,
        "device_gate_status": "recorded_and_checked" if gated else "not_recorded",
        "processes": processes,
        "blocks": blocks,
        "worker_hashes": workers,
        "validation": {
            "raw_worker_log_and_array_hashes": True,
            "complete_abba": True,
            "raw_exact_trace_agreement": True,
            "inputs_unchanged": True,
            "loaded_project_and_system_identity": True,
            "producer_ratios_match_recomputed": reported_matches,
        },
        "ratio_source": "raw worker observations; producer ratios never used",
    }


def metric_summary(blocks):
    return {
        metric: {
            "geomean_ratio": geomean(
                [b["candidate_over_baseline"][metric] for b in blocks]
            ),
            "block_ratio_min": min(
                b["candidate_over_baseline"][metric] for b in blocks
            ),
            "block_ratio_max": max(
                b["candidate_over_baseline"][metric] for b in blocks
            ),
            "observed_slower_blocks": sum(
                b["candidate_over_baseline"][metric] > 1 for b in blocks
            ),
            "paired_blocks": len(blocks),
        }
        for metric in METRICS
    }


def compare(manifest, base):
    require(
        set(manifest) == {"schema_version", "sessions"}
        and type(manifest["schema_version"]) is int
        and manifest["schema_version"] == 1,
        "comparison manifest schema differs",
    )
    require(
        isinstance(manifest["sessions"], list) and manifest["sessions"], "no sessions"
    )
    profiles, cached, seen_ab, seen_workers = {}, {}, set(), set()
    aa_reports, aa_roots, aa_workers = {}, {}, set()
    for item in manifest["sessions"]:
        require(
            set(item) == {"profile", "session", "runner", "aa", "ab"},
            "session fields differ",
        )
        require(
            all(isinstance(item[k], str) and item[k] for k in item),
            "empty session field",
        )

        def path(name):
            return (Path(base) / item[name]).resolve()

        runner_hash = digest(path("runner"))
        collections = {}
        for kind in ("aa", "ab"):
            key = (str(path(kind)), runner_hash)
            if key not in cached:
                cached[key] = read_collection(path(kind), runner_hash)
            collections[kind] = cached[key]
        aa, ab = collections["aa"], collections["ab"]
        require(
            aa["comparison"] == "aa" and ab["comparison"] == "ab", "AA/AB roles differ"
        )
        require(
            aa["protocol_fingerprint"] == ab["protocol_fingerprint"],
            "AA/AB fingerprint differs",
        )
        baseline = ab["artifact_wheel_sha256"]["baseline"]
        require(
            aa["artifact_wheel_sha256"]
            == {"baseline": baseline, "candidate": baseline},
            "AA baseline wheel differs from AB",
        )
        require(
            ab["config"].get("calibration", {}).get("sha256") == aa["report_sha256"],
            "AB calibration does not reference this exact AA report",
        )
        require(
            aa["config"].get("calibration") is None, "AA has unexpected calibration"
        )
        for key in (
            "correctness",
            "system_runtime_identity",
            "host",
            "gpu_identity",
            "inputs_guard",
        ):
            require(aa[key] == ab[key], "AA/AB " + key + " differs")
        require(
            aa["wheel_manifests"]["baseline"]["native_files"]
            == aa["wheel_manifests"]["candidate"]["native_files"]
            == ab["wheel_manifests"]["baseline"]["native_files"],
            "AA/AB baseline native files differ",
        )
        aa_root, aa_hash = aa["config"]["output_root"], aa["report_sha256"]
        if aa_hash not in aa_reports:
            require(
                aa_root not in aa_roots,
                "duplicate AA output masquerading as another collection",
            )
            require(
                not (aa_workers | seen_workers).intersection(aa["worker_hashes"]),
                "reused AA worker observation",
            )
            aa_reports[aa_hash] = aa_root
            aa_roots[aa_root] = aa_hash
            aa_workers.update(aa["worker_hashes"])
        else:
            require(
                aa_reports[aa_hash] == aa_root,
                "same AA report assigned a different original output",
            )
        original_root = ab["config"]["output_root"]
        require(
            ab["report_sha256"] not in seen_ab and original_root not in seen_ab,
            "duplicate AB report/output masquerading as another session",
        )
        require(
            not (seen_workers | aa_workers).intersection(ab["worker_hashes"]),
            "reused AB worker observation",
        )
        seen_ab.update((ab["report_sha256"], original_root))
        seen_workers.update(ab["worker_hashes"])
        cohort = {
            k: ab[k]
            for k in (
                "protocol_fingerprint",
                "artifact_wheel_sha256",
                "system_runtime_identity",
                "host",
                "gpu_identity",
            )
        }
        profile = profiles.setdefault(
            item["profile"], {"cohort": cohort, "sessions": []}
        )
        require(
            profile["cohort"] == cohort,
            "different protocols/artifacts/hosts combined in one profile",
        )
        require(
            item["session"] not in [s["session"] for s in profile["sessions"]],
            "duplicate session label",
        )
        profile["sessions"].append(
            {"session": item["session"], "runner_sha256": runner_hash, **collections}
        )
    for profile in profiles.values():
        sessions = profile["sessions"]
        unique_aa = {s["aa"]["report_sha256"]: s["aa"] for s in sessions}
        # A/A reused by another A/B collection is not another calibration session.
        aa_blocks = [b for value in unique_aa.values() for b in value["blocks"]]
        ab_blocks = [b for s in sessions for b in s["ab"]["blocks"]]
        reasons = []
        for kind, blocks, count in (
            ("aa", aa_blocks, len(unique_aa)),
            ("ab", ab_blocks, len(sessions)),
        ):
            if len(blocks) < MIN_BLOCKS:
                reasons.append(
                    f"{kind}: {len(blocks)} paired ABBA blocks < {MIN_BLOCKS}"
                )
            if count < MIN_SESSIONS:
                reasons.append(
                    f"{kind}: {count} distinct collection sessions < {MIN_SESSIONS}"
                )
        if any(
            s[k]["device_gate_status"] != "recorded_and_checked"
            for s in sessions
            for k in ("aa", "ab")
        ):
            reasons.append("physical GPU admission/ownership evidence not recorded")
        profile.update(
            evidence_insufficient=bool(reasons),
            evidence_insufficient_reasons=reasons,
            counts={
                "aa_collections": len(unique_aa),
                "ab_collections": len(sessions),
                "aa_paired_blocks": len(aa_blocks),
                "ab_paired_blocks": len(ab_blocks),
                "aa_processes": len(aa_blocks) * 4,
                "ab_processes": len(ab_blocks) * 4,
            },
            aa_metrics=metric_summary(aa_blocks),
            ab_metrics=metric_summary(ab_blocks),
        )
        profile["observed_slower_metrics"] = [
            m for m, v in profile["ab_metrics"].items() if v["geomean_ratio"] > 1
        ]
    return {
        "status": "DESCRIPTIVE_OBSERVATIONS_ONLY",
        "performance_qualified": False,
        "evidence_insufficient": any(
            p["evidence_insufficient"] for p in profiles.values()
        ),
        "estimator": "process geomean of stable requests -> two processes per label -> ABBA block ratio; equal block weights",
        "sampling_unit": "one four-process paired ABBA block; requests and decode tokens are not independent samples",
        "session_definition": "distinct immutable benchmark invocation reports/output roots; labels do not prove temporal independence",
        "confidence_intervals": None,
        "inference": "No significance, non-inferiority, multiple-metric hypothesis tests or noise subtraction; min/max are observed block ranges",
        "warning": "Count thresholds are necessary bookkeeping only. No metric cancels another metric's observed slowdown. Modern/legacy/model scopes are not interchangeable.",
        "validation_scope": "Offline bytes, raw timing arithmetic, recorded exact traces and identities; no re-execution of model mathematics or continuous hardware exclusivity verification",
        "profiles": profiles,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "output already exists")
    try:
        result = compare(read_json(args.manifest), args.manifest.resolve().parent)
        code = 0
    except (ValueError, KeyError, TypeError, OSError, OverflowError) as error:
        result = {
            "status": "INVALID_EVIDENCE",
            "performance_qualified": False,
            "evidence_insufficient": True,
            "error": str(error),
        }
        code = 1
    result["comparison_tool_sha256"] = digest(Path(__file__))
    result["manifest_sha256"] = digest(args.manifest)
    result["python_optimization"] = sys.flags.optimize
    payload = json.dumps(result, indent=2, allow_nan=False).encode() + b"\n"
    with args.output.open("xb") as stream:
        stream.write(payload)
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("status", "performance_qualified", "evidence_insufficient")
            }
        )
    )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
