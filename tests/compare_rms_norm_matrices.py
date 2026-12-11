"""Compare recorded RMS matrices; never infer execution from compile success."""

import argparse
import hashlib
import json
from pathlib import Path
import re


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parse_run(log, device, interface):
    lines = Path(log).read_text(encoding="utf-8").splitlines()
    summaries = [json.loads(line) for line in lines if line.startswith('{"status"')]
    if (
        len(summaries) != 1
        or not lines
        or lines[-1] != json.dumps(summaries[0], separators=(",", ":"))
    ):
        raise ValueError("one complete terminal matrix result is required")
    summary = summaries[0]
    pairs = 9 if device == "gpu" else 4
    cases = pairs * 13 + (3 if interface == "legacy" else 26)
    observations = pairs * (73 if interface == "legacy" else 37) + (
        3 if interface == "legacy" else 2
    )
    passed = [line[5:] for line in lines if line.startswith("PASS ")]
    if (
        summary.get("status") != "PASS"
        or summary.get("device") != device
        or summary.get("cases") != cases
        or summary.get("observations") != observations
        or len(passed) != cases
        or len(set(passed)) != cases
        or any(line.startswith(("FAIL", "SKIP")) for line in lines)
    ):
        raise ValueError("matrix did not execute its complete required case set")
    records = {}
    for line in lines:
        if not line.startswith("OBSERVATION "):
            continue
        matched = re.fullmatch(
            r"OBSERVATION ([A-Za-z0-9_.-]+\.bin) bytes=([1-9][0-9]*)", line
        )
        if not matched or matched[1] in records:
            raise ValueError("invalid or duplicate observation")
        records[matched[1]] = int(matched[2])
    if len(records) != observations:
        raise ValueError("matrix output dumping is incomplete")
    return records


def baseline_name(name, interface):
    if interface == "legacy":
        return name
    for canonical, legacy in (
        ("_functional_full.bin", "_call_full.bin"),
        ("_functional_default.bin", "_call_short.bin"),
        ("_prepared_half_eps.bin", "_full_to_full_live_eps.bin"),
    ):
        if name.endswith(canonical):
            return name[: -len(canonical)] + legacy
    if name.endswith("_address_rebind.bin") or re.fullmatch(
        r"(?:cpu|graph)_replay_[01]\.bin", name
    ):
        return name
    raise ValueError("canonical output has no explicit old semantic counterpart")


def compare_outputs(old_dir, new_dir, old_hashes, records, interface):
    old_dir, new_dir = Path(old_dir).resolve(), Path(new_dir).resolve()
    if old_dir == new_dir:
        raise ValueError("baseline and candidate output directories must differ")
    if {p.name for p in new_dir.glob("*.bin")} != set(records):
        raise ValueError("candidate files differ from executed observation list")
    if {p.name for p in old_dir.glob("*.bin")} != set(old_hashes):
        raise ValueError("baseline files differ from frozen observation list")
    for name, digest in old_hashes.items():
        if Path(name).name != name or sha(old_dir / name) != digest:
            raise ValueError("baseline output fingerprint differs")
    result = {}
    for name, size in records.items():
        old_name = baseline_name(name, interface)
        if old_name not in old_hashes:
            raise ValueError("missing old output for " + name)
        candidate = new_dir / name
        baseline = old_dir / old_name
        if candidate.stat().st_size != size or baseline.stat().st_size != size:
            raise ValueError("output byte length differs for " + name)
        if candidate.read_bytes() != baseline.read_bytes():
            raise ValueError("same-path bitwise mismatch for " + name)
        result[name] = {"baseline": old_name, "bytes": size, "sha256": sha(candidate)}
    return result


def assess(args):
    old = json.loads(args.old_report.read_text(encoding="utf-8"))
    if old.get("status") != "OLD_PUBLIC_RMS_MATRIX_PASSED" or not old.get(
        "source_unchanged"
    ):
        raise ValueError("baseline matrix was not successfully calibrated")
    source_hashes = {Path(k).name: v for k, v in old["source_sha256"].items()}
    if sha(args.candidate_header) != source_hashes["rms_norm_suite.h"]:
        raise ValueError(
            "candidate and baseline must use the same public test component"
        )
    if (
        args.interface == "legacy"
        and sha(args.candidate_source)
        != source_hashes["test_rms_norm_public_matrix.cc"]
    ):
        raise ValueError("old/new legacy matrices must have identical source")
    old_ops = next(
        v for k, v in old["libraries"].items() if k.endswith("/libinfiniops.so")
    )
    if sha(args.old_ops) != old_ops:
        raise ValueError("baseline library fingerprint differs")
    records = parse_run(args.candidate_log, args.device, args.interface)
    compared = compare_outputs(
        args.old_dump,
        args.candidate_dump,
        old[args.device]["observations"],
        records,
        args.interface,
    )
    return {
        "status": "SAME_PATH_BITWISE_EQUAL",
        "device": args.device,
        "interface": args.interface,
        "old_ops_sha256": old_ops,
        "candidate_ops_sha256": sha(args.candidate_ops),
        "candidate_source_sha256": sha(args.candidate_source),
        "public_component_sha256": sha(args.candidate_header),
        "candidate_log_sha256": sha(args.candidate_log),
        "baseline_report_sha256": sha(args.old_report),
        "compared": len(compared),
        "outputs": compared,
        "sdk_qualified": False,
        "scope": "Selected RMSNorm matrix only; CPU/GPU not cross-compared; no performance qualification.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in (
        "old-report",
        "old-dump",
        "old-ops",
        "candidate-source",
        "candidate-header",
        "candidate-log",
        "candidate-dump",
        "candidate-ops",
        "output",
    ):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--interface", choices=("legacy", "canonical"), required=True)
    args = parser.parse_args()
    try:
        result = assess(args)
    except (ValueError, KeyError, OSError) as error:
        args.output.write_text(
            json.dumps(
                {"status": "FAILED", "error": str(error), "sdk_qualified": False},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        raise SystemExit(str(error)) from error
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": result["status"],
                "compared": result["compared"],
                "sdk_qualified": False,
            }
        )
    )
