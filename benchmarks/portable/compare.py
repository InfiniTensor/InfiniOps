"""Compare one validate log to a frozen device run without hiding lost coverage."""
import argparse
from collections import Counter
import json
from pathlib import Path


def load(path):
    records, manifests = [], []
    for line in path.read_text().splitlines():
        if not line.startswith("{"):
            continue
        row = json.loads(line)
        if row.get("record") == "run_manifest":
            manifests.append(row)
        elif "case" in row and "status" in row:
            records.append(row)
    if len(manifests) != 1 or not records:
        raise ValueError(f"{path}: expected exactly one nonempty device log")
    devices = {(r["device"], r["device_index"]) for r in records}
    fingerprints = {r["build_expected_sdk"]["sha256"] for r in records}
    if len(devices) != 1 or len(fingerprints) != 1:
        raise ValueError(f"{path}: mixed devices or SDKs")
    manifest = manifests[0]
    seen = {(r["case"], r["case_hash"]) for r in records}
    required = {(r["case"], r["case_hash"]) for r in manifest["required_selected"]}
    if not required.issubset(seen) or len(seen) != manifest["selected_cases"]:
        raise ValueError(f"{path}: incomplete case log")
    return devices.pop(), fingerprints.pop(), records


def classify(records):
    verified, rejected, errors = Counter(), Counter(), []
    for row in records:
        key = (row["case"], row["case_hash"], row.get("entry", ""), row["provider"])
        if row["status"] in ("pass", "expected_rejection"):
            verified[key + (row["status"],)] += 1
        elif row["status"] == "fail" and row["reason"].startswith("domain_rejected:"):
            rejected[key] += 1
        elif row["status"] != "not_qualified":
            errors.append(row)
    if not verified:
        raise ValueError("no verified invocations")
    return verified, rejected, errors


def compare(reference, candidate):
    device, before, old = load(reference)
    other, after, new = load(candidate)
    if device != other:
        raise ValueError(f"device changed from {device} to {other}")
    good, gaps, _ = classify(old)
    current, remaining, errors = classify(new)
    return dict(device=device, baseline=before, candidate=after, verified=sum(current.values()),
                previous=sum(good.values()), lost=list((good-current).elements()),
                new_domain_rejections=list((remaining-gaps).elements()),
                domain_rejections=sum(remaining.values()), errors=errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    result = compare(**vars(parser.parse_args()))
    print(json.dumps(result, ensure_ascii=False))
    raise SystemExit(int(bool(result["lost"] or result["new_domain_rejections"] or result["errors"])))
