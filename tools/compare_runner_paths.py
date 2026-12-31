"""Pair default API calls with named Plan.call samples from one runner process."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


def paired(log):
    rows = {}
    manifest = None
    identity = None
    for line in log:
        if not line.lstrip().startswith("{") or not ('"record"' in line or '"status"' in line):
            continue
        row = json.loads(line)
        if row.get("record") == "run_manifest":
            if manifest:
                raise ValueError("multiple runner sessions")
            manifest = row
            continue
        if row.get("status") != "pass":
            continue
        if not manifest or (row["device"] != "cpu" and manifest.get("explicit_stream") is not True):
            raise ValueError("missing session or explicit device stream")
        target = (row["device"], row["device_index"], row["build_expected_sdk"]["sha256"])
        if identity is None:
            identity = target
        if target != identity:
            raise ValueError("changed device or build")
        key = row["case"], row["case_hash"]
        if row["entry"] == "functional_default":
            label, metric = "", "synchronized_functional_us"
        elif row["entry"] == "provider":
            label, metric = row["provider"], "synchronized_call_us"
            if not label:
                raise ValueError("unnamed provider")
        else:
            continue
        readings = row.get(metric)
        if readings is None:
            continue
        if len(readings) != 7 or not all(type(t) in (float, int) and math.isfinite(t) and t > 0
                                         for t in readings):
            raise ValueError(f"invalid timing for {key}")
        group = rows.setdefault(key, {})
        if label in group:
            raise ValueError(f"duplicate {metric} for {key}")
        group[label] = median(readings)

    for (case, fingerprint), group in sorted(rows.items()):
        direct = group.pop("", None)
        if direct is None:
            continue  # e.g. provider-only dtype probes
        if not group:
            raise ValueError(f"missing Plan for {case}")
        for provider, plan in sorted(group.items()):
            yield dict(device=identity[0], device_index=identity[1], library=identity[2],
                       case=case, case_hash=fingerprint, provider=provider, timed_providers=len(group),
                       plan_us=plan, functional_us=direct, difference_us=round(direct - plan, 6),
                       difference_pct=round(100 * (direct / plan - 1), 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.log.open() as log:
        rows = list(paired(log))
    if not rows:
        parser.error("no paired timings")
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
