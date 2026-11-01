#!/usr/bin/env python3
"""Complete only a recorded CCL failure caused by an overly broad NCCL include.

Retains the original report/logs. RT and Ops must already have succeeded, and
their installed library bytes must remain unchanged. No source patch is made.
"""

import argparse
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conformance import baseline_build as builder
from conformance.sources import check_sources, sha256_file, write_json_new


def validate_previous(report, config):
    if (
        report.get("status") != "FAILED"
        or report.get("output_root") != config["output_root"]
    ):
        raise ValueError("Expected the matching failed baseline build report")
    if report.get("errors") != ["BuildError: Command failed: InfiniCCL-build"]:
        raise ValueError("Only the documented CCL build failure may be completed")
    results = {entry["id"]: entry for entry in report["results"]}
    for name in ("InfiniRT", "InfiniOps"):
        for phase in ("configure", "build", "install"):
            if results.get(f"{name}-{phase}", {}).get("returncode") != 0:
                raise ValueError(
                    "RT/Ops must have actually built and installed successfully"
                )
    if report.get("source_after", {}).get("status") != "verified" or report.get(
        "artifacts_after"
    ) != report.get("artifacts_before"):
        raise ValueError("The failed run did not preserve verified inputs")


def complete(config):
    out = Path(config["output_root"])
    previous_path = out / "report.json"
    previous = json.loads(previous_path.read_text())
    validate_previous(previous, config)
    if (
        check_sources(config["source_root"], config["source_lock"])["status"]
        != "verified"
    ):
        raise ValueError("Source integrity mismatch")
    if sha256_file(config["source_lock"]) != previous["source_lock_sha256"]:
        raise ValueError("Source lock changed")
    artifacts = builder.verify_artifacts(
        config["artifact_root"], config["artifact_manifest"]
    )
    if artifacts != previous["artifacts_before"]:
        raise ValueError("Artifact inputs changed")
    prefix = out / "sdk"
    preserved = {
        name: sha256_file(prefix / "lib" / name)
        for name in ("libinfinirt.so", "libinfiniops.so")
    }
    plan = {
        "scope": "sdk-build-only; CCL configuration repair; no LM/GPU qualification",
        "sdk_qualified": False,
        "original_report_sha256": sha256_file(previous_path),
        "original_report": str(previous_path),
        "config": config,
        "builder_sha256": sha256_file(Path(__file__).resolve()),
        "preserved_rt_ops": preserved,
        "commands": [
            c
            for c in builder._commands(config, out)
            if c["id"].startswith("InfiniCCL-")
        ],
    }
    write_json_new(out / "completion-plan.json", plan)
    target = out / "dependencies/nccl/include"
    target.mkdir(parents=True, exist_ok=False)
    source = Path(artifacts["components"]["nccl"]["path"]) / "include/nccl.h"
    shutil.copy2(source, target / "nccl.h")
    report = {
        **plan,
        "status": "RUNNING",
        "sdk_built": False,
        "results": [],
        "errors": [],
    }
    try:
        for command in plan["commands"]:
            log = out / "logs" / (command["id"] + "-isolated-nccl.log")
            result = builder._run(
                command["argv"],
                cwd=out,
                env=builder._environment(config, out),
                log_path=log,
                timeout=600,
            )
            report["results"].append({**command, **result, "log": str(log)})
            if result["returncode"] != 0:
                raise ValueError("CCL completion command failed: " + command["id"])
        required = (
            *builder.EXPECTED_INSTALL,
            "share/licenses/InfiniOps/LICENSE",
            "share/licenses/InfiniOps/THIRD_PARTY.txt",
        )
        installed = {}
        for relative in required:
            path = (prefix / relative).resolve(strict=True)
            if (
                not path.is_relative_to(prefix.resolve())
                or not path.is_file()
                or path.stat().st_size == 0
            ):
                raise ValueError("Missing or external installed artifact: " + relative)
            installed[relative] = sha256_file(path)
        report["installed_files"] = installed
    except Exception as error:
        report["errors"].append(str(error))
    finally:
        try:
            report["source_after"] = check_sources(
                config["source_root"], config["source_lock"]
            )
            report["artifacts_after"] = builder.verify_artifacts(
                config["artifact_root"], config["artifact_manifest"]
            )
            if (
                report["source_after"]["status"] != "verified"
                or report["artifacts_after"] != artifacts
            ):
                raise ValueError("Original source/artifact inputs changed")
            if sha256_file(config["source_lock"]) != previous["source_lock_sha256"]:
                raise ValueError("Original source lock changed")
            if sha256_file(previous_path) != plan["original_report_sha256"]:
                raise ValueError("Original failure report changed")
            for name, digest in preserved.items():
                if sha256_file(prefix / "lib" / name) != digest:
                    raise ValueError("Previously built RT/Ops artifact changed")
        except Exception as error:
            report["errors"].append("Post-completion integrity: " + str(error))
        report["sdk_built"] = not report["errors"] and "installed_files" in report
        report["status"] = "BUILT" if report["sdk_built"] else "FAILED"
        write_json_new(out / "completion-report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    result = complete(json.loads(args.config.read_text()))
    print(
        json.dumps(
            {k: result[k] for k in ("status", "sdk_built", "sdk_qualified", "errors")},
            indent=2,
        )
    )
    raise SystemExit(0 if result["status"] == "BUILT" else 1)
