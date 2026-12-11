#!/usr/bin/env python3
"""Compare frozen synthetic LM executions; never qualify a complete SDK."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from conformance.sources import sha256_file, write_json_new  # noqa: E402
from run_small_lm import verify_fixture, verify_wheel, validate_media  # noqa: E402
from small_lm_fixtures import FAMILIES, W4_FAMILIES, execution_policy  # noqa: E402

SHARED = ("libinfinirt.so", "libinfiniccl.so", "sampling.so", "libtvm_ffi.so")


def validate_records(baseline, candidate, *, baseline_label="baseline",
                     require_same_execution=False):
    if baseline_label not in {"baseline", "candidate"}:
        raise ValueError("Invalid frozen reference label")
    for record, label in ((baseline, baseline_label), (candidate, "candidate")):
        status = "SYNTHETIC_MECHANISM_" + label.upper() + "_RECORDED"
        if (
            record.get("label") != label
            or record.get("status") != status
            or record.get("errors") != []
        ):
            raise ValueError("Both recorded executions must genuinely complete")
        if record.get("family") not in FAMILIES:
            raise ValueError("Unsupported fixture family")
        policy = execution_policy(record["family"])
        if record["family"] not in {"moe", "gated_delta", "mamba"} and (
            record.get("execution") != policy
            or record.get("cpu_weight_audit") != policy["cpu_weight_audit"]
        ):
            raise ValueError(
                "Missing or changed extended checkpoint execution/audit policy"
            )
        if record.get("execution", policy) != policy:
            raise ValueError("Checkpoint execution policy differs")
        media = validate_media(record)
        target = record.get("target_model")
        if record["family"] == "minicpm_eagle_target":
            if not isinstance(target, dict) or (
                target.get("family") != "minicpm4_mup"
                or not target.get("fixture_before")
                or target.get("fixture_before") != target.get("fixture_after")
                or not target.get("cpu_post_load_native_weights_verified")
                or target.get("gpu_original_loader_and_finalizer_completed") is not True
                or target.get("cache_reset_hidden_states_bitwise_equal") is not True
            ):
                raise ValueError(
                    "Eagle requires genuine target checkpoint/load/reset evidence"
                )
        elif target is not None:
            raise ValueError("Unexpected target model evidence")
        if (
            record["fixture_before"] != record["fixture_after"]
            or record["wheel_tree_before"] != record["wheel_tree_after"]
        ):
            raise ValueError("Execution input immutability failed")
        if record.get("gpu_original_loader_and_finalizer_completed") is not True:
            raise ValueError("Original loader/finalizer was not observed")
        if record.get("cache_reset_token_ids_equal") is not True:
            raise ValueError("Original reset did not reproduce token IDs")
        logits_expected = policy["full_logits"]
        if record.get("cache_reset_logits_bitwise_equal") is not (
            True if logits_expected else None
        ):
            raise ValueError(
                "Missing logits/reset evidence or fabricated recurrent-model logits qualification"
            )
        if record["family"] in W4_FAMILIES:
            if (
                record.get("cpu_post_load_native_weights_verified") is not None
                or not record.get("cpu_loaded_parameter_metadata_verified")
                or not record.get("raw_checkpoint_weights_verified")
                or not record.get("cpu_post_load_byte_audit_limitation")
            ):
                raise ValueError(
                    "Missing W4 raw-byte/public-metadata evidence or fabricated post-load byte audit"
                )
            if set(record["raw_checkpoint_weights_verified"]) != set(
                record["cpu_loaded_parameter_metadata_verified"]
            ):
                raise ValueError("Incomplete W4 public-metadata key audit")
        elif not record.get("cpu_post_load_native_weights_verified"):
            raise ValueError("Missing real checkpoint weight verification")
        sessions = record["sessions"]
        if len(sessions) != 2 or [s["session"] for s in sessions] != [0, 1]:
            raise ValueError("Exactly two original-reset sessions are required")
        for session in sessions:
            if session["prompt_token_ids"] != [1, 7, 13, 23, 42, 17]:
                raise ValueError("Fixture prompt changed")
            steps = session["steps"]
            if len(steps) != 8 or [s["index"] for s in steps] != list(range(8)):
                raise ValueError("Missing or reordered prefill/decode steps")
            tokens = [s["token_id"] for s in steps]
            if tokens != session["generated_token_ids"] or any(
                type(t) is not int or not 0 <= t < 512 for t in tokens
            ):
                raise ValueError("Invalid or inconsistent generated token IDs")
            for step in steps:
                hidden = step.get("target_hidden_states")
                if target:
                    expected_hidden = f"session-{session['session']}-target-hidden-{step['index']:03d}.npy"
                    if not isinstance(hidden, dict) or (
                        hidden.get("file") != expected_hidden
                        or not hidden.get("sha256")
                        or hidden.get("shape")
                        != [1, 6 if step["index"] == 0 else 1, 256]
                        or hidden.get("dtype") != "float16"
                        or hidden.get("nonzero") is not True
                        or hidden.get("source")
                        != "Unmodified MiniCPM4 public forward_raw output hidden_states"
                    ):
                        raise ValueError("Missing real per-step target hidden states")
                elif hidden is not None:
                    raise ValueError("Unexpected target hidden states")
                if media and step.get("visual_input_supplied") is not (
                    step["index"] == 0
                ):
                    raise ValueError("Visual input was not supplied on each prefill")
                if logits_expected:
                    expected_file = (
                        f"session-{session['session']}-logits-{step['index']:03d}.npy"
                    )
                    if step.get("logits_file") != expected_file or not step.get(
                        "logits_sha256"
                    ):
                        raise ValueError("Missing complete logits evidence")
                elif any(
                    step.get(key) is not None
                    for key in ("logits_file", "logits_sha256", "execution_report")
                ):
                    raise ValueError(
                        "Fixed recurrent-model public API cannot supply logits/report evidence"
                    )
        if sessions[0]["generated_token_ids"] != sessions[1]["generated_token_ids"]:
            raise ValueError("Claimed reset equality differs from actual sessions")
    for field in (
        "family",
        "fixture_before",
        "cache",
        "runner_sha256",
        "native_key_audit",
        "cpu_post_load_native_weights_verified",
        "derived_weights",
        "output_evidence",
    ):
        if baseline[field] != candidate[field]:
            raise ValueError("Comparison inputs or same-source runner differ: " + field)
    for field in (
        "device",
        "execution",
        "cpu_weight_audit",
        "media_input",
        "raw_checkpoint_weights_verified",
        "cpu_loaded_parameter_metadata_verified",
        "cpu_post_load_byte_audit_limitation",
        "target_model",
    ):
        if baseline.get(field) != candidate.get(field):
            raise ValueError("Comparison execution/audit inputs differ: " + field)
    if require_same_execution and execution_policy(baseline["family"])["full_logits"]:
        for left, right in zip(baseline["sessions"], candidate["sessions"], strict=True):
            for first, second in zip(left["steps"], right["steps"], strict=True):
                report = first.get("execution_report")
                if not isinstance(report, dict) or not report.get("mode") or report != second.get("execution_report"):
                    raise ValueError("Missing or changed per-step execution report")


def observed_runtime(record):
    result = {}
    for path, digest in record["loaded_libraries"]["external_runtime_files"].items():
        name = Path(path).name
        if name in result or sha256_file(path) != digest:
            raise ValueError("Recorded external runtime identity changed or duplicates")
        result[name] = digest
    if not result:
        raise ValueError("Missing actual loaded-runtime evidence")
    return result


def compare(baseline_root, candidate_root, candidate_ops_sha256, *,
            baseline_label="baseline", require_same_execution=False,
            baseline_wheel_report=None, candidate_wheel_report=None):
    if not re.fullmatch(r"[0-9a-f]{64}", candidate_ops_sha256):
        raise ValueError("Explicit frozen candidate Ops SHA256 is required")
    baseline_root, candidate_root = Path(baseline_root), Path(candidate_root)
    baseline = json.loads((baseline_root / "report.json").read_text())
    candidate = json.loads((candidate_root / "report.json").read_text())
    validate_records(baseline, candidate, baseline_label=baseline_label,
                     require_same_execution=require_same_execution)
    wheels = []
    for record, explicit_report in ((baseline, baseline_wheel_report),
                                    (candidate, candidate_wheel_report)):
        if verify_fixture(Path(record["fixture"])) != record["fixture_before"]:
            raise ValueError("Actual checkpoint differs from recorded input")
        wheel_root = Path(record["wheel_root"])
        build_report = (Path(explicit_report) if explicit_report is not None
                        else wheel_root.parent / "report.json")
        if sha256_file(build_report) != record["wheel_report_sha256"]:
            raise ValueError("Wheel build evidence changed")
        frozen, tree = verify_wheel(wheel_root, build_report)
        if (
            tree != record["wheel_tree_before"]
            or frozen["wheel"]["wheel_sha256"] != record["wheel_sha256"]
        ):
            raise ValueError("Actual wheel differs from executed wheel")
        wheels.append(frozen["wheel"]["native_files"])
    if wheels[1]["infinilm/_lib/libinfiniops.so"] != candidate_ops_sha256:
        raise ValueError("Candidate wheel does not contain the selected SDK Ops")
    shared = {}
    on_metax = (baseline.get("device") or {}).get("type") == "metax"
    for name in SHARED:
        key = "infinilm/_lib/" + name
        # These helpers are optional in the fixed MetaX distribution.
        if on_metax and name in ("sampling.so", "libtvm_ffi.so") and all(
            key not in native for native in wheels
        ):
            continue
        if key not in wheels[0] or wheels[0][key] != wheels[1].get(key):
            raise ValueError("Comparison requires identical shared runtime: " + name)
        shared[name] = wheels[0][key]
    if observed_runtime(baseline) != observed_runtime(candidate):
        raise ValueError("Device runtime bytes differ")
    tokens_equal, logits_equal, compared_logits = True, True, 0
    hidden_equal, compared_hidden = True, 0
    token_only = not execution_policy(baseline["family"])["full_logits"]
    for first, second in zip(baseline["sessions"], candidate["sessions"]):
        tokens_equal &= first["generated_token_ids"] == second["generated_token_ids"]
        for a, b in zip(first["steps"], second["steps"]):
            if baseline["family"] == "minicpm_eagle_target":
                ha, hb = a["target_hidden_states"], b["target_hidden_states"]
                da, db = (
                    sha256_file(baseline_root / ha["file"]),
                    sha256_file(candidate_root / hb["file"]),
                )
                if da != ha["sha256"] or db != hb["sha256"]:
                    raise ValueError("Actual target hidden state bytes changed")
                hidden_equal &= da == db
                compared_hidden += 1
            if token_only:
                continue
            da, db = (
                sha256_file(baseline_root / a["logits_file"]),
                sha256_file(candidate_root / b["logits_file"]),
            )
            if da != a["logits_sha256"] or db != b["logits_sha256"]:
                raise ValueError("Actual logits bytes changed")
            logits_equal &= da == db
            compared_logits += 1
    equal = tokens_equal and logits_equal and hidden_equal
    return {
        "format_version": 1,
        "sdk_qualified": False,
        "status": (
            "SYNTHETIC_TOKEN_IDS_EQUAL"
            if token_only
            else "SYNTHETIC_LOGITS_BITWISE_EQUAL"
        )
        if equal
        else "SYNTHETIC_MECHANISM_MISMATCH",
        "scope": "Selected synthetic TP1 eager mechanism only; recurrent public API cases have no logits observation; no performance or whole-SDK qualification",
        "family": baseline["family"],
        "tokens_equal": bool(tokens_equal),
        "logits_bitwise_equal": None if token_only else bool(logits_equal),
        "logits_compared": compared_logits,
        "execution_reports_compared": compared_logits if require_same_execution else 0,
        "target_hidden_states_compared": compared_hidden,
        "target_hidden_states_bitwise_equal": bool(hidden_equal)
        if compared_hidden
        else None,
        "candidate_ops_sha256": candidate_ops_sha256,
        "shared_runtime_sha256": shared,
        "baseline_report_sha256": sha256_file(baseline_root / "report.json"),
        "candidate_report_sha256": sha256_file(candidate_root / "report.json"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline-wheel-report", type=Path,
                        help="Build receipt when the baseline wheel was extracted elsewhere")
    parser.add_argument("--candidate-wheel-report", type=Path,
                        help="Build receipt when the candidate wheel was extracted elsewhere")
    parser.add_argument("--candidate-ops-sha256", required=True)
    parser.add_argument("--baseline-label", choices=("baseline", "candidate"), default="baseline",
                        help="Recorded label of an immutable prior result")
    parser.add_argument("--require-same-execution", action="store_true",
                        help="Require matching per-step reports where the fixed LM exposes them")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.baseline, args.candidate, args.candidate_ops_sha256,
                     baseline_label=args.baseline_label,
                     require_same_execution=args.require_same_execution,
                     baseline_wheel_report=args.baseline_wheel_report,
                     candidate_wheel_report=args.candidate_wheel_report)
    write_json_new(args.output, result)
    print(json.dumps({"status": result["status"], "sdk_qualified": False}))
    return 1 if result["status"] == "SYNTHETIC_MECHANISM_MISMATCH" else 0


if __name__ == "__main__":
    raise SystemExit(main())
