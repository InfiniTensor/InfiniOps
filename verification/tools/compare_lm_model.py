#!/usr/bin/env python3
"""Compare complete locked greedy model records, without broader qualification."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conformance.sources import sha256_file, write_json_new

ALLOWED_DIFFERENCES = {"label", "wheel", "wheel_sha256", "output_root"}


def comparable(baseline, candidate):
    for record, label in ((baseline, "baseline"), (candidate, "candidate")):
        if (
            record.get("status") != "REPRESENTATIVE_FUNCTIONAL_COMPLETED"
            or record.get("command", {}).get("returncode") != 0
        ):
            raise ValueError("Both model executions must have genuinely completed")
        if (
            record["config"]["label"] != label
            or record["inputs_before"] != record["inputs_after"]
        ):
            raise ValueError("Model role or input immutability mismatch")
    a = {k: v for k, v in baseline["config"].items() if k not in ALLOWED_DIFFERENCES}
    b = {k: v for k, v in candidate["config"].items() if k not in ALLOWED_DIFFERENCES}
    if a != b or baseline["inputs_before"] != candidate["inputs_before"]:
        raise ValueError("Model settings or locked inputs differ")
    steps = baseline["config"]["new_tokens"]
    for record in (baseline, candidate):
        result = record["result"]
        if (
            len(result["steps"]) != steps
            or len(result["generated_token_ids"]) != steps
            or [s["index"] for s in result["steps"]] != list(range(steps))
        ):
            raise ValueError("Missing, extra or reordered decode evidence")
        if (
            record["config"]["graph"]
            and not result["hardware_graph_observed_for_all_decode"]
        ):
            raise ValueError("Graph fallback cannot satisfy a Graph comparison")
    if (
        baseline["result"]["prompt_token_ids"]
        != candidate["result"]["prompt_token_ids"]
    ):
        raise ValueError("Tokenized inputs differ")


def compare(baseline_root, candidate_root):
    baseline_root, candidate_root = Path(baseline_root), Path(candidate_root)
    baseline = json.loads((baseline_root / "report.json").read_text())
    candidate = json.loads((candidate_root / "report.json").read_text())
    comparable(baseline, candidate)
    shared_runtime = {}
    for root, record in ((baseline_root, baseline), (candidate_root, candidate)):
        manifest = json.loads((root / "wheel.manifest.json").read_text())[
            "native_files"
        ]
        runtime = {}
        for name in (
            "libinfinirt.so",
            "libinfiniccl.so",
            "sampling.so",
            "libtvm_ffi.so",
        ):
            relative = "infinilm/_lib/" + name
            actual = sha256_file(root / "wheel-extracted" / relative)
            if actual != manifest[relative]:
                raise ValueError("Selected shared runtime bytes changed")
            runtime[name] = actual
        for path, digest in record["result"]["loaded_libraries"][
            "external_runtime_files"
        ].items():
            name = Path(path).name
            if name in runtime and runtime[name] != digest:
                raise ValueError("Conflicting external runtime identities")
            runtime[name] = digest
        if shared_runtime and runtime != shared_runtime:
            raise ValueError(
                "Baseline and candidate do not use identical RT/CCL/sampling/TVM/CUDA/NCCL"
            )
        shared_runtime = runtime
    records = []
    for index, (a, b) in enumerate(
        zip(baseline["result"]["steps"], candidate["result"]["steps"])
    ):
        expected_name = f"logits-{index:03d}.npy"
        if a["logits_file"] != expected_name or b["logits_file"] != expected_name:
            raise ValueError("Logits evidence path is not the canonical step filename")
        da, db = (
            sha256_file(baseline_root / expected_name),
            sha256_file(candidate_root / expected_name),
        )
        if da != a["logits_sha256"] or db != b["logits_sha256"]:
            raise ValueError("Stored logits bytes were modified")
        records.append(
            {
                "index": index,
                "baseline_sha256": da,
                "candidate_sha256": db,
                "bitwise_equal": da == db,
            }
        )
    tokens_equal = (
        baseline["result"]["generated_token_ids"]
        == candidate["result"]["generated_token_ids"]
    )
    equal = tokens_equal and all(record["bitwise_equal"] for record in records)
    return {
        "format_version": 1,
        "status": "REPRESENTATIVE_BITWISE_EQUAL"
        if equal
        else "REPRESENTATIVE_MISMATCH",
        "sdk_qualified": False,
        "scope": "One locked representative model/configuration; no performance or general SDK qualification",
        "baseline_report": str(baseline_root / "report.json"),
        "candidate_report": str(candidate_root / "report.json"),
        "baseline_report_sha256": sha256_file(baseline_root / "report.json"),
        "candidate_report_sha256": sha256_file(candidate_root / "report.json"),
        "shared_runtime_sha256": shared_runtime,
        "generated_tokens_equal": tokens_equal,
        "steps": records,
        "tensor_parallel_size": candidate["config"]["tensor_parallel_size"],
        "graph": candidate["config"]["graph"],
        "execution_report_scope": "Rank 0 public report after all workers complete; no separate per-rank Graph observation",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = compare(args.baseline, args.candidate)
    write_json_new(args.output, result)
    print(json.dumps({"status": result["status"], "sdk_qualified": False}))
    return 0 if result["status"] == "REPRESENTATIVE_BITWISE_EQUAL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
