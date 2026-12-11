"""Read-only fixed-source Graph inventory; writes only this experiment report.

This is a deliberately bounded source audit, not a C++ capability evaluator.
Pinned imported bytes, the reviewed inheritance exceptions and fixed cardinality
must match. No declaration becomes a hardware qualification through this tool.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "verification"))
from conformance.sources import check_sources, read_lock  # noqa: E402


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evidence(path: str, needle: str | None = None) -> dict:
    file = ROOT / path
    result = {"path": path, "sha256": digest(file)}
    if needle is not None:
        text = file.read_text(encoding="utf-8")
        assert needle in text, (path, needle)
        result["line"] = text[: text.index(needle)].count("\n") + 1
    return result


def main() -> None:
    if not __debug__:
        raise RuntimeError("This fixed-source audit must run with assertions enabled")
    lock_path = ROOT / "profiles/infini_lm/inputs/stack.lock.json"
    lock = read_lock(lock_path)
    integrity = check_sources(ROOT / "verification/.cache/sources", lock_path)
    assert integrity["status"] == "verified", integrity
    manifest_path = ROOT / "providers/lm_native/source-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["revision"] == lock["projects"]["InfiniOps"]["revision"]
    assert len(manifest["capabilities"]) == 53 and len(manifest["providers"]) == 64
    assert len(manifest["files"]) == 192
    for record in manifest["files"]:
        assert (
            lock["projects"]["InfiniOps"]["files"][record["source"]] == record["sha256"]
        )
        assert (
            digest(ROOT / "providers/lm_native" / record["destination"])
            == record["sha256"]
        )
    declarations_root = ROOT / "legacy/frozen/infiniops-1ca4777"
    declarations_path = declarations_root / "public-inputs.json"
    declarations = json.loads(declarations_path.read_text(encoding="utf-8"))
    assert declarations["revision"] == manifest["revision"]
    assert len(declarations["files"]) == 65
    assert {
        path.relative_to(declarations_root).as_posix()
        for path in declarations_root.rglob("*")
        if path.is_file()
    } == set(declarations["files"]) | {"public-inputs.json"}
    for relative, expected in declarations["files"].items():
        assert lock["projects"]["InfiniOps"]["files"][relative] == expected
        assert digest(declarations_root / relative) == expected
    default = evidence(
        "legacy/include/infini/ops/compat/operator.h",
        "virtual bool capture_safe() const { return false; }",
    )
    old_default = evidence(
        "verification/.cache/sources/InfiniOps/src/operator.h",
        "virtual bool capture_safe() const { return false; }",
    )
    rows = []
    for provider in manifest["providers"]:
        path = "providers/lm_native/src/" + provider["header"]
        text = (ROOT / path).read_text(encoding="utf-8")
        match = re.search(r"class Operator<" + provider["cpp_name"] + r"\s*[,>]", text)
        assert match, provider
        body = text[match.start() :].split("\ntemplate <>", 1)[0]
        declaration = re.search(
            r"bool capture_safe\(\) const override\s*\{\s*return ([^;]+);", body
        )
        classification = "INHERITED_FALSE"
        expression = "false"
        basis = [evidence(path), default, old_default]
        if provider["device"] == "nvidia" and provider["cpp_name"] in ("Tril", "Triu"):
            assert not declaration and "triangular_detail::CudaTriangular" in body
            classification, expression = "DECLARED_TRUE", "true"
            basis = [
                evidence(path),
                evidence(
                    "providers/lm_native/src/native/cuda/ops/triangular/kernel.h",
                    "bool capture_safe() const override { return true; }",
                ),
            ]
        elif declaration:
            expression = declaration[1]
            if expression == "true":
                classification = "DECLARED_TRUE"
            else:
                assert (provider["cpp_name"], expression) in (
                    ("Cat", "capture_safe_"),
                    ("Embedding", "!max_norm_.has_value()"),
                )
                classification = "INSTANCE_CONDITIONAL"
            basis = [evidence(path, declaration[0])]
        assert provider["device"] != "cpu" or classification == "INHERITED_FALSE"
        rows.append(
            {
                **provider,
                "capture_classification": classification,
                "return_expression": expression,
                "basis": basis,
                "hardware_execution_performed_by_this_audit": False,
                "all_supported_domain_capture_verified": False,
            }
        )
    counts = Counter(
        row["device"] + ":" + row["capture_classification"] for row in rows
    )
    assert counts == {
        "cpu:INHERITED_FALSE": 13,
        "nvidia:DECLARED_TRUE": 33,
        "nvidia:INSTANCE_CONDITIONAL": 2,
        "nvidia:INHERITED_FALSE": 16,
    }, counts
    keys = [
        {
            **capability,
            "physical_providers": [
                {
                    k: row[k]
                    for k in ("cpp_name", "device", "slot", "capture_classification")
                }
                for row in rows
                if row["operator"] == capability["operator"]
            ],
        }
        for capability in manifest["capabilities"]
    ]
    assert [key["operator"] for key in keys if not key["physical_providers"]] == [
        "upsample_bicubic2d"
    ]
    lm = "verification/.cache/sources/InfiniLM/"
    anchors = [
        (
            "include/infini/ops/provider_sdk.h",
            "bool capture_safe() const { return kernel_->capture_safe(); }",
        ),
        (
            "legacy/include/infini/ops/compat/provider.h",
            "bool capture_safe() const override { return kernel_->capture_safe(); }",
        ),
        (
            "legacy/include/infini/ops/compat/contract.h",
            "bool capture_safe() const override { return plan.capture_safe(); }",
        ),
        (
            "legacy/include/infini/ops/compat/operator.h",
            "bool capture_safe() const override { return plan_ && plan_->capture_safe(); }",
        ),
        (
            lm + "csrc/execution/submit.hpp",
            "void submit(infinilm::runtime::Runtime &runtime, RecordingPolicy policy",
        ),
        (lm + "csrc/execution/submit.hpp", "class RuntimeWorkspaceHandle"),
        (lm + "csrc/execution/graph/graph.hpp", "struct ExecutionReport"),
        (lm + "csrc/execution/graph/graph.cc", "kStreamCaptureModeRelaxed"),
        (
            lm + "csrc/execution/graph/graph.cc",
            "previous->device_graph_->synchronize();",
        ),
        (
            lm + "csrc/execution/graph/graph.cc",
            'execution_report_.fallback_reason = "unqualified_capture_operator";',
        ),
        (
            lm + "csrc/execution/graph/graph.cc",
            "if (require_device_graph_ && execution_report_.device_graph_segments == 0)",
        ),
        (lm + "csrc/execution/graph/graph.cc", "replay_failed_ = true;"),
        (
            lm + "csrc/runtime/runtime.cc",
            "allocation_lease = device_memory_allocator_->commit_pin_mode();",
        ),
        (
            lm + "csrc/engine/request_sampling.cpp",
            "sampling cannot be recorded before request RNG is explicit",
        ),
        (
            "verification/.cache/sources/InfiniRT/src/reusable_memory_pool.cc",
            "pool cannot grow during CUDA stream capture",
        ),
        (
            "providers/lm_native/src/native/cuda/nvidia/ops/gemm/handle_owner.h",
            "GEMM instance used by a different worker thread",
        ),
        (
            "providers/lm_native/src/native/cuda/nvidia/ops/w4_marlin/kernel.h",
            "No capture promise without a qualified frozen launch.",
        ),
        (
            "tools/prepare_native_add.py",
            'signatures = [("  bool capture_safe()", "  bool capture_safe()")]',
        ),
        ("tools/prepare_native_rms.py", 'preserved["capture_safe"]'),
    ]
    historical = ROOT / "profiles/infini_lm/inputs/lm-candidate-r9-functional-result.json"
    result = json.loads(historical.read_text(encoding="utf-8"))
    graph_cases = [
        {
            "tensor_parallel_size": item["tensor_parallel_size"],
            "reports": item["decode_execution_reports"],
            "scope": item["execution_report_scope"],
        }
        for item in result["qwen"]
        if item["graph"]
    ]
    assert len(graph_cases) == 2 and all(
        len(case["reports"]) == 7 for case in graph_cases
    )
    assert all(
        r["device_graph_segments"] == 1
        and r["host_segments"] == 0
        and not r["fallback_reason"]
        for case in graph_cases
        for r in case["reports"]
    )
    report = {
        "schema_version": 1,
        "status": "STATIC_FIXED_SOURCE_INVENTORY_COMPLETED",
        "scope": "No runtime/product edits; no hardware execution or final-candidate Graph qualification",
        "source_integrity": integrity,
        "pinned_revisions": {
            name: row["revision"] for name, row in lock["projects"].items()
        },
        "manifest": evidence("providers/lm_native/source-manifest.json"),
        "raw_imported_files_hash_verified": 192,
        "public_declaration_input_files_hash_verified": 65,
        "public_declaration_input_manifest": evidence(
            declarations_path.relative_to(ROOT).as_posix()
        ),
        "counts": {
            "public_keys": 53,
            "physical_providers": 64,
            **dict(sorted(counts.items())),
        },
        "providers": rows,
        "keys": keys,
        "source_anchors": [evidence(path, needle) for path, needle in anchors],
        "historical_evidence": {
            "lm_r9_report": evidence(
                str(historical.relative_to(ROOT)).replace("\\", "/")
            ),
            "qwen_graph_cases": graph_cases,
            "limitations": [
                "One eight-step request per Qwen configuration; prefill eager; seven decode reports.",
                "Only rank 0's report after workers complete, not per-rank node provenance.",
                "Historical r9/r12 results do not qualify any later candidate, including r16.",
                "Per-op and external RMS Graph tests do not prove a vendor/native/external mixed Graph.",
            ],
            "rms_installed_gpu_log": evidence(
                "verification/evidence/rms-norm-installed-r12/run-canonical-gpu.log"
            ),
            "external_historical_audit": evidence(
                "verification/evidence/rms-sdk-r12-independent-review/README.md"
            ),
        },
        "guardrails": [
            "Preserve original capture_safe bool, native algorithm, default slot and LM submit/replay paths.",
            "Unknown or false means unqualified, not proven impossible to capture.",
            "Keep LM's existing explicit host segments and synchronization; add no hidden fallback.",
            "Graph eligibility is per prepared instance, context, mode, domain and dependency version.",
            "Ops supplies eligibility/resources; the framework/RT owns Graph construction and execution.",
        ],
        "audit_tool_sha256": digest(Path(__file__)),
    }
    output = Path(__file__).with_name("audit.json")
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "counts": report["counts"],
                "output": str(output),
                "sha256": digest(output),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
