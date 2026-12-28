"""Suggest low-priority device defaults from an ATen admission CSV and a joint run.

Use an audited ATen-only CSV. Older exports only identify the provider by
entry, so their exporting verifier must have checked each ATen provider name.
The separate output package requires a fresh build and full qualification.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import re
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aten_pack.qualify import joint_log
from device_catalog import device_names


def _digest(value):
    return bool(re.fullmatch("[0-9a-f]{64}", value))


def _previous(rows, device):
    old = defaultdict(dict)
    for row in rows:
        if row["device"] != device:
            continue
        if row["status"] == "expected_rejection":
            continue
        case, entry = row["case"], row["entry"]
        key, sep, name = case.partition("/")
        if (not sep or not name or not key or row["status"] != "pass" or
                entry not in ("provider", "functional_default") or
                not _digest(row["library"]) or not _digest(row["case_hash"])):
            raise ValueError(f"invalid ATen admission: {case}")
        pair = old[key].setdefault(case, {})
        if entry in pair:
            raise ValueError(f"ambiguous ATen admission: {case}")
        pair[entry] = row
    if not any("functional_default" in pair for cases in old.values() for pair in cases.values()):
        raise ValueError(f"no previous ATen defaults on {device}")
    return old


def _joint(lines, device, library):
    current = defaultdict(list)

    def observe():
        for line in lines:
            if line.lstrip().startswith("{"):
                row = json.loads(line)
                if row.get("record") == "run_manifest" and device != "cpu" and not row.get("explicit_stream"):
                    raise ValueError("expected explicit device stream")
                if "case" in row:
                    current[row["case"].split("/", 1)[0]].append(row)
            yield line

    # Exhaust the validator, including its checks on other providers and the summary.
    for _ in joint_log(observe(), device, library):
        pass
    return current


def _rank(rows, required):
    """Rank by breadth, then normalized time over the same cases, then provider ID."""
    timings = defaultdict(dict)
    for row in rows:
        if row["status"] == "pass" and row["entry"] == "provider":
            timings[row["provider"]][row["case"]] = median(row["synchronized_call_us"])
    eligible = {p: values for p, values in timings.items() if required <= values.keys()}
    if not eligible:
        return [], []
    common = set.intersection(*(set(times) for times in eligible.values()))
    fastest = {case: min(times[case] for times in eligible.values()) for case in common}
    ranking = [dict(provider=p, passed=len(times),
                    relative_median=median(times[case] / fastest[case] for case in common))
               for p, times in eligible.items()]
    ranking.sort(key=lambda item: (-item["passed"], item["relative_median"], item["provider"]))
    return ranking, sorted(common)


def propose(previous, lines, device, library, policies=()):
    if device not in device_names() or not _digest(library):
        raise ValueError("invalid target or library identity")
    old = _previous(previous, device)
    current = _joint(lines, device, library)
    reserved = set()
    for policy in policies:
        reserved.update(policy["defaults"])
        for field in ("device_defaults", "fallback_device_defaults"):
            reserved.update(policy.get(field, {}).get(device, {}))
    choices, gaps = {}, {}
    for key, cases in old.items():
        defaults = {case for case, pair in cases.items() if "functional_default" in pair}
        if not defaults:
            continue
        rows = current.get(key, [])
        passed = {(r["case"], r["provider"]): r["case_hash"] for r in rows if r["status"] == "pass"}
        missing = sorted(case for case in defaults if (case, "policy_default") not in passed)
        changed = sorted(case for case in defaults - set(missing) if
                         passed[case, "policy_default"] != cases[case]["functional_default"]["case_hash"])
        if not missing and not changed:
            continue
        reasons = []
        if key in reserved:
            reasons.append("declared_policy")
        if any(r["provider"] == "policy_default" or r.get("entry") == "functional_default" for r in rows):
            reasons.append("existing_functional_path")
        if len({r["provider"] for r in rows if r.get("entry") == "provider" and r["status"] == "pass"}) < 2:
            reasons.append("no_competing_providers")
        provider = "aten." + key
        unmatched = []
        for case in sorted(defaults):
            prior = cases[case].get("provider")
            default = cases[case]["functional_default"]
            if (not prior or prior.get("provider", provider) != provider or
                    prior["library"] != default["library"] or prior["case_hash"] != default["case_hash"] or
                    passed.get((case, provider)) != prior["case_hash"]):
                unmatched.append(case)
        if unmatched:
            reasons.append("unmatched_aten_evidence")
        ranking, common = _rank(rows, defaults) if not reasons else ([], [])
        uncovered = []
        if ranking:
            choices[key] = ranking[0]["provider"]
            uncovered = sorted({case for case, _ in passed if (case, choices[key]) not in passed})
        gaps[key] = dict(missing_defaults=missing, changed_fingerprints=changed,
                         provider_only=sorted(cases.keys() - defaults),
                         unmatched=unmatched, blocked_by=reasons, ranking=ranking,
                         shared_timing_cases=common, additional_cases_without_winner=uncovered)
    package = dict(name=f"aten_suggested_{device}", defaults={}, fallback_device_defaults={device: choices})
    report = dict(device=device, library=library, candidate_only=True, gaps=gaps,
                  prior_provider_identity="requires an audited ATen-only export")
    return package, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("previous", "log", "destination"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--device", required=True, choices=device_names())
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--policy", type=Path, action="append", default=[], help="existing package.json, repeatable")
    args = parser.parse_args()
    policies = [json.loads(path.read_text()) for path in args.policy]
    with args.previous.open(encoding="utf-8-sig", newline="") as previous, args.log.open() as log:
        package, report = propose(csv.DictReader(previous), log, args.device, args.sha256, policies)
    out = args.destination
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        root = Path(temp) / "policy"
        root.mkdir()
        for name, data in (("package", package), ("report", report)):
            (root / (name + ".json")).write_text(json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n")
        root.rename(out)
    print(len(report["gaps"]), "contracts with missing or changed defaults,",
          len(package["fallback_device_defaults"][args.device]), "suggestions requiring revalidation")


if __name__ == "__main__":
    main()
