#!/usr/bin/env python3
"""Audit the first Hygon FP32 Llama pair against its frozen wheels and DTK stack."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys
from zipfile import BadZipFile, ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conformance.runtime_libraries import read_runtime_lock, verify_runtime_paths
from conformance.sources import manifest_digest, sha256_file, tree_manifest, write_json_new
from tools.build_lm import audit_wheel
from tools.probe_metax_lm_checkpoint import FULL_PCI_BDF, load_hygon_stack_lock


BUILD_LOCK = Path(__file__).resolve().parents[1] / "baseline/lm-native-build-inputs.lock.json"
LIBRARIES = ("libinfiniops.so", "libinfinirt.so", "libinfiniccl.so", "libinfinilm_runtime.so")
RUNTIME_LOCK_NAME = "runtime.lock.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_build(root, build_lock):
    report = read_json(root / "report.json")
    require(report["status"] == "BUILT_AND_IMPORTED" and report["lm_built"] is True,
            f"{root.name}: fixed LM build did not complete")
    inputs = report["inputs_before"]
    require(inputs == report["inputs_after"]
            and inputs["source_lock_sha256"] == build_lock["source_lock_sha256"]
            and inputs["dependencies_lock_sha256"] == build_lock["gitlink_lock_sha256"]
            and report["work_sources_after"]["status"] == "verified",
            f"{root.name}: source or dependency lock mismatch")
    require(report["environment_before"] == report["environment_after"]
            and report["sdk_before"] == report["sdk_after"], f"{root.name}: build inputs changed")
    wheel = report["wheel"]
    filename = wheel["filename"]
    require(re.fullmatch(r"[A-Za-z0-9_.+-]+\.whl", filename)
            and audit_wheel(root / "dist" / filename, report["sdk_before"]["files"]) == wheel,
            f"{root.name}: wheel bytes differ from the fixed build")
    return report


def check_build_pair(directory):
    build_lock = read_json(BUILD_LOCK)
    builds = {arm: check_build(directory / f"{arm}-lm", build_lock)
              for arm in ("old", "new")}
    old, new = builds.values()
    require(old["inputs_before"] == new["inputs_before"]
            and old["environment_before"] == new["environment_before"]
            and old["work_sources_after"]["manifest_sha256"] == new["work_sources_after"]["manifest_sha256"]
            and old["wheel"]["wheel_sha256"] != new["wheel"]["wheel_sha256"],
            "Arms must use the same fixed LM inputs and distinct wheels")
    return builds


def installed_payload(wheel_path, site):
    # These fixed wheels install directly under the site prefix. pip rewrites
    # RECORD and may add install-location metadata to the package.
    with ZipFile(wheel_path) as wheel:
        mutable_metadata = set()
        expected = {}
        for name in wheel.namelist():
            if name.endswith(".dist-info/RECORD"):
                directory = name.rsplit("/", 1)[0]
                metadata_names = ("INSTALLER", "REQUESTED", "RECORD", "direct_url.json")
                mutable_metadata.update(f"{directory}/{item}" for item in metadata_names)
            elif not name.endswith("/"):
                expected[name] = hashlib.sha256(wheel.read(name)).hexdigest()
    actual = tree_manifest(site)
    for name, digest in expected.items():
        require(actual.get(name) == digest, f"{site.name}: installed file differs from wheel: {name}")
    extra = set(actual) - expected.keys() - mutable_metadata
    require(not extra, f"{site.name}: unexpected installed payload: {sorted(extra)}")
    return {name: actual[name] for name in expected}


def check_public_installations(directory, builds, expected_ops, stack):
    installed = {}
    for arm, build in builds.items():
        wheel = build["wheel"]
        prefix = directory / f"{arm}-lm"
        libraries = wheel["native_files"]
        require(libraries["infinilm/_lib/libinfiniops.so"] == expected_ops[arm],
                f"{arm}: Ops differ from the frozen selection")
        for library in ("libinfinirt.so", "libinfiniccl.so"):
            require(libraries[f"infinilm/_lib/{library}"] == stack[library],
                    f"{arm}: unexpected {library}")
        files = installed_payload(prefix / "dist" / wheel["filename"], directory / f"{arm}-site")
        installed[arm] = {
            "wheel_sha256": wheel["wheel_sha256"],
            "ops_sha256": expected_ops[arm],
            "installed_file_count": len(files),
            "installed_manifest_sha256": manifest_digest(files),
            "build_report_sha256": sha256_file(prefix / "report.json"),
        }
    return installed


def preflight(directory, expected_ops):
    stack, stack_hash = load_hygon_stack_lock(directory / "hygon-stack.lock.json")
    builds = check_build_pair(directory)
    return {"status": "HYGON_LM_SMOKE_PRODUCTS_VERIFIED",
            "scope": "Fixed build reports, wheels, and dedicated installed sites before device admission",
            "stack_lock_sha256": stack_hash,
            "arms": check_public_installations(directory, builds, expected_ops, stack),
            "device_executed": False}


def validate_execution_report(report):
    counts = ("device_graph_segments", "host_segments", "operator_count")
    require(set(report) == {"mode", "fallback_reason", *counts}
            and isinstance(report["fallback_reason"], str)
            and all(type(report[n]) is int and report[n] >= 0 for n in counts),
            "Malformed fixed LM execution report")
    device, host, operators = (report[n] for n in counts)
    mode = report["mode"]
    if mode == "eager":
        require(device == host == operators == 0, "Eager report contains graph work")
        return
    expected = "host_replay" if device == 0 else ("mixed_graph" if host else "device_graph")
    require(mode == expected and (device == 0 or operators > 0),
            "Execution mode contradicts graph work in the report")


def validate_arm(directory, label, build, stack, stack_hash, gpu, bdf, graph):
    require((directory / f"{label}-smoke.exit").read_text().strip() == "0",
            f"{label}: worker did not exit successfully")
    logfile = directory / f"{label}-smoke.log"
    records = [json.loads(line) for line in logfile.read_text(encoding="utf-8").splitlines()
               if line.startswith('{"status":')]
    require([record["status"] for record in records] == ["STEP"] * 5 + ["COMPLETED"],
            f"{label}: incomplete or ambiguous worker log")
    result = records[-1]
    native_files = build["wheel"]["native_files"]
    require(result["infinilm_extension_sha256"] == native_files[build["wheel"]["root_extension"]]
            and result["libraries"] == {n: native_files[f"infinilm/_lib/{n}"] for n in LIBRARIES},
            f"{label}: loaded InfiniLM or project DSO differs from the wheel")
    for name in ("libinfinirt.so", "libinfiniccl.so"):
        require(result["libraries"][name] == stack[name], f"{label}: unexpected {name}")
    device = result["device_admission"]
    require(device["stack_lock_sha256"] == stack_hash and device["pci_bdf"] == bdf
            and device["visible_index"] == gpu and device["runtime_sha256"] == stack["libcudart.so.12"]
            and device["blas_sha256"] == stack["libcublas.so.12"],
            f"{label}: device or DTK stack differs from the frozen selection")
    require(result["workload"] == {"device": "hygon", "prompt_length": 1, "decode_steps": 4,
                                   "graph_requested": graph, "paged": False, "sample": False}
            and result["cache_length"] == 128, f"{label}: smoke workload differs")
    raw = (directory / f"{label}-logits.bin").read_bytes()
    require(len(raw) == 5 * 512 * 4 and result["logits_output"] == {
        "format": "<f", "shape": [5, 512], "sha256": hashlib.sha256(raw).hexdigest(),
    }, f"{label}: complete FP32 logits payload differs from worker receipt")
    steps = result["cases"]
    require(len(steps) == 5 and records[:-1] == [{"status": "STEP", **step} for step in steps],
            f"{label}: per-step records differ")
    for index, step in enumerate(steps):
        payload = raw[index * 2048:(index + 1) * 2048]
        values = struct.unpack("<512f", payload)
        require(step["phase"] == ("prefill" if index == 0 else "decode")
                and step["logits_sha256"] == hashlib.sha256(payload).hexdigest()
                and all(map(math.isfinite, values))
                and step["token"] == max(range(512), key=values.__getitem__),
                f"{label}: invalid complete logits or greedy token at step {index}")
        validate_execution_report(step["execution_report"])
    return result, raw


def verify_fixture(directory):
    model = directory / "model"
    fixture = read_json(model / "fixture.lock.json")
    files = {name: digest for name, digest in tree_manifest(model).items()
             if name != "fixture.lock.json"}
    require(files and fixture == {"files": files, "manifest_sha256": manifest_digest(files)},
            "Dense checkpoint differs from its lock")
    return fixture["manifest_sha256"]


def verify_worker_runtime_attestations(smoke, workers):
    lock_file = smoke / RUNTIME_LOCK_NAME
    if not lock_file.exists():
        require(all("runtime_attestation" not in worker for worker in workers.values()),
                "Workers reported vendor mappings without their frozen runtime lock")
        return {}

    data = lock_file.read_bytes()
    lock = read_runtime_lock(data)
    lock_sha256 = hashlib.sha256(data).hexdigest()
    attestations = {}
    for arm, result in workers.items():
        report = result.get("runtime_attestation")
        require(isinstance(report, dict) and report.get("lock_sha256") == lock_sha256,
                f"{arm}: missing or changed vendor runtime lock")
        at_import, after = report.get("at_import"), report.get("after_execution")
        require(isinstance(at_import, dict) and isinstance(after, dict),
                f"{arm}: malformed vendor runtime attestation")
        actual = verify_runtime_paths({entry["path"] for entry in after.values()}, lock)
        require(after == actual and all(actual.get(name) == entry for name, entry in at_import.items()),
                f"{arm}: vendor runtime evidence differs from the frozen inputs")
        attestations[arm] = report
    return {"vendor_runtime_lock_sha256": lock_sha256, "vendor_runtime_attestations": attestations}


def compare(directory, smoke, *, gpu, bdf, graph, expected_ops):
    stack, stack_hash = load_hygon_stack_lock(directory / "hygon-stack.lock.json")
    builds = check_build_pair(directory)
    installed = check_public_installations(directory, builds, expected_ops, stack)
    old, new = builds["old"], builds["new"]
    baseline, old_logits = validate_arm(smoke, "old", old, stack, stack_hash, gpu, bdf, graph)
    candidate, new_logits = validate_arm(smoke, "new", new, stack, stack_hash, gpu, bdf, graph)
    ops = {"old": baseline["libraries"]["libinfiniops.so"],
           "new": candidate["libraries"]["libinfiniops.so"]}
    require(ops == expected_ops and ops["old"] != ops["new"],
            "Loaded Ops differ from the frozen old/candidate selection")
    fixture = verify_fixture(directory)
    require(baseline["locked_fixture"] == candidate["locked_fixture"] == fixture
            and baseline["device_admission"] == candidate["device_admission"],
            "Checkpoint or DTK device identity changed between arms")
    require(old_logits == new_logits and baseline["cases"] == candidate["cases"],
            "Candidate changed logits, tokens or execution reports")
    modes = [case["execution_report"]["mode"] for case in candidate["cases"]]
    require(graph or modes == ["eager"] * 5, "Eager smoke unexpectedly left eager execution")
    native_graph = graph and all(mode in {"device_graph", "mixed_graph"} for mode in modes[1:])
    runtime_attestations = verify_worker_runtime_attestations(smoke, {"old": baseline, "new": candidate})
    return {
        "status": "HYGON_LM_SMOKE_PAIR_MATCHED",
        "scope": "Fixed FP32 Llama B1/P1/D4 smoke only",
        "graph_requested": graph, "actual_modes": modes, "all_decode_used_native_graph": native_graph,
        "fixture_manifest_sha256": fixture, "logits_sha256": candidate["logits_output"]["sha256"],
        "device_admission": candidate["device_admission"],
        "lm_source_manifest_sha256": old["work_sources_after"]["manifest_sha256"],
        "wheel_sha256": {arm: build["wheel"]["wheel_sha256"] for arm, build in builds.items()},
        "ops_sha256": ops,
        "installed_manifest_sha256": {arm: site["installed_manifest_sha256"] for arm, site in installed.items()},
        "worker_log_sha256": {arm: sha256_file(smoke / f"{arm}-smoke.log") for arm in builds},
        "sdk_qualified": False,
        **runtime_attestations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Fixed build and checkpoint directory")
    parser.add_argument("--smoke-dir", type=Path, help="Independent old/new worker receipts")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--pci-bdf")
    parser.add_argument("--old-ops-sha256", required=True)
    parser.add_argument("--new-ops-sha256", required=True)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--preflight", action="store_true",
                        help="Verify both dedicated pip installations without accessing a device")
    args = parser.parse_args()
    expected_ops = {"old": args.old_ops_sha256, "new": args.new_ops_sha256}
    if (any(not re.fullmatch(r"[0-9a-f]{64}", digest) for digest in expected_ops.values())
            or len(set(expected_ops.values())) != 2):
        parser.error("Expected distinct frozen old and candidate Ops SHA-256 values")
    try:
        if args.preflight:
            if args.smoke_dir is not None or args.gpu is not None or args.pci_bdf or args.graph:
                parser.error("--preflight only checks artifacts; omit device and smoke result arguments")
            result = preflight(args.run_dir, expected_ops)
        else:
            if args.smoke_dir is None or args.gpu is None or args.gpu < 0 or not FULL_PCI_BDF.fullmatch(args.pci_bdf or ""):
                parser.error("Expected a smoke directory, a nonnegative device index and a full PCI address")
            result = compare(args.run_dir, args.smoke_dir, gpu=args.gpu, bdf=args.pci_bdf.lower(),
                             graph=args.graph, expected_ops=expected_ops)
            write_json_new(args.smoke_dir / "pair.json", result)
    except (OSError, ValueError, KeyError, TypeError, BadZipFile) as error:
        parser.exit(1, f"Hygon smoke audit failed: {error}\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
