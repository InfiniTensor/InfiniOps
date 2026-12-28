"""Audit overload-level migration evidence. Never infer equivalence from a name.

Inputs are CSV ledgers and optional independent reference measurements. Direct
records are paired by input and output digests. Cross-backend probes use one
canonical suite input + golden hash and are reported separately. Neither
category proves equivalence over a full signature's domain.
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import re


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(value):
    require(re.fullmatch("[0-9a-f]{64}", value or ""), "invalid SHA-256 identity")
    return value


def index(rows, *fields):
    result = {}
    for row in rows:
        key = tuple(row[f] for f in fields)
        require(all(key) and key not in result, f"invalid or duplicate key {key}")
        result[key] = row
    require(result, "empty input ledger")
    return result


def verify_signatures(signatures, bindings):
    """Check the inventory against independently parsed master declarations."""
    actual = index(signatures, "master", "overload")
    expected = index(bindings, "name", "overload")
    require(len(actual) == len(expected), "reference inventory size mismatch")
    for (op, number), row in expected.items():
        require(type(number) is int and number > 0, "invalid overload number")
        key = op, str(number)
        require(key in actual, f"missing source declaration {key}")
        args = ",".join(f"{kind} {name}" for name, kind in row["args"])
        require(actual[key]["master_parameters"] == args and
                actual[key]["master_ATen_projection"] == row["key"],
                f"reference declaration changed for {key}")


def contract_name(contract):
    name, sep, signature = contract.partition("@")
    require(name.startswith("infini.") and sep and signature, f"invalid contract {contract}")
    return name.removeprefix("infini.")


def device_pairs(lines, before, after, library):
    """Pair stable, successful device calls by input and independent reference.

    The runner's "ok" means it met its own tolerance. Keep the output digests
    and measured errors so a tolerance pass cannot become a bitwise match.
    """
    sha(library)
    runs = defaultdict(dict)
    identities = {}
    current = None
    require(before != after, "identical version labels")
    for line in lines:
        if not line.startswith("{"):
            continue
        item = json.loads(line)
        event = item["event"]
        if event == "start":
            require(current is None, "incomplete run")
            name = item["version"]
            iteration = str(item["round"])
            require(iteration and iteration not in runs[name], "duplicate round")
            identity = (sha(item["dll"]), sha(item["client"]), sha(item["inputs"]),
                        item["torch"], item["gpu"])
            require(identities.setdefault(name, identity) == identity, "unstable run identity")
            current = {}
            runs[name][iteration] = current
        elif event == "summary":
            require(current and item["failed"] == 0 and item["passed"] == len(current),
                    "incomplete or failed run")
            current = None
        else:
            require(event == "ok" and current is not None, "failed or unexpected record")
            key = (item["op"], item["dtype"], tuple(item["shape"]))
            require(key not in current, "duplicate direct sample")
            output = sha(item["output_sha256"])
            reference = sha(item["reference_sha256"])
            error = item.get("max_abs", 0 if output == reference else None)
            require(type(error) in (float, int) and math.isfinite(error) and error >= 0 and
                    (output != reference or error == 0), "missing or inconsistent output error")
            current[key] = (sha(item["input_sha256"]), reference, output, error)
    require(current is None and before in runs and after in runs, "missing run")
    require(identities[after][0] == library and identities[before][0] != library,
            "incorrect candidate or identical library")
    require(identities[before][2:] == identities[after][2:], "reference environment differs")
    require(runs[before].keys() == runs[after].keys() and len(runs[before]) >= 2,
            "missing comparison round")
    left = next(iter(runs[before].values()))
    right = next(iter(runs[after].values()))
    for name, expected in ((before, left), (after, right)):
        require(all(observed == expected for observed in runs[name].values()),
                "inconsistent direct measurements")
    require(left.keys() == right.keys(), "incomplete direct comparison")
    pairs = []
    for key in sorted(left):
        a, b = left[key], right[key]
        require(a[:2] == b[:2], "input or independent reference changed")
        pairs.append(dict(op=key[0], dtype=key[1], shape=key[2],
                          input_sha256=a[0], reference_sha256=a[1],
                          before_output=a[2], after_output=b[2],
                          before_max_abs=a[3], after_max_abs=b[3],
                          exact=a[2] == b[2], matches_oracle=a[2] == b[2] == a[1]))
    return pairs


def direct_samples(lines, before, after, library):
    """Only fully bitwise comparisons are eligible for the strict ledger."""
    pairs = device_pairs(lines, before, after, library)
    require(all(row["matches_oracle"] for row in pairs),
            "output differs from independent reference")
    return Counter(row["op"] for row in pairs)


def runner_samples(lines, platform, library):
    """Collect positive cases with matching policy and explicit implementations.

    Consume one complete native test run. The caller independently verifies the
    loaded library. An SDK fingerprint alone only identifies the build target.
    Provider-only precision probes do not qualify as public API evidence.
    """
    sha(library)
    required = None
    summary = None
    seen = set()
    stats = Counter()
    passed = defaultdict(set)
    cases = {}
    for line in lines:
        if not line.lstrip().startswith("{"):
            continue
        row = json.loads(line)
        if row.get("record") == "run_manifest":
            require(required is None, "multiple run manifests")
            require(platform == "cpu" or row.get("explicit_stream") is True,
                    "accelerator run needs an explicit stream")
            required = index(row["required_selected"], "case")
            require(len(required) == row["required_selected_cases"], "incomplete selected cases")
            continue
        require(required and summary is None, "records outside a run")
        if row.get("record") == "run_summary":
            summary = row
            continue
        if "case" not in row:
            continue
        case = row["case"]
        fingerprint = sha(row["case_hash"])
        require(row["device"] == platform and
                row.get("build_expected_sdk", {}).get("sha256") == library, "target mismatch")
        require(cases.setdefault(case, fingerprint) == fingerprint and
                ((case,) not in required or required[case,]["case_hash"] == fingerprint),
                "input or reference changed")
        entry, provider = row.get("entry"), row.get("provider")
        key = case, entry, provider
        require(key not in seen, "duplicate test result")
        seen.add(key)
        stats[row["status"]] += 1
        if row["status"] != "pass":
            require(row["status"] in ("expected_rejection", "not_qualified", "not_applicable"),
                    "failed test result")
            continue
        require(entry in ("provider", "functional_default"), "unknown entry")
        require(provider and (provider == "policy_default") == (entry == "functional_default"),
                "incorrect invocation path")
        timing = row.get("synchronized_call_us" if entry == "provider"
                         else "synchronized_functional_us")
        require(timing and all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in timing),
                "invalid direct-call samples")
        passed[case].add(entry)
    require(summary and summary["status"] in ("pass", "development_pass"),
            "missing or failed summary")
    require(all(k[0] in cases for k in required), "missing required cases")
    for field, count in (("executed_invocations", stats["pass"]),
                         ("expected_rejections", stats["expected_rejection"]),
                         ("unsupported_cases", 0)):
        require(summary.get(field, count) == count, f"inconsistent {field}")
    return {case: cases[case] for case, entries in passed.items()
            if (case,) in required and entries == {"provider", "functional_default"}}


def matched_replays(probes, samples):
    """Join independently observed source probes by full case identity.

    Keep failures and precision differences separate from initialization effects.
    Identical names without the input and oracle hash never count as replays.
    """
    pairs = index(probes, "master", "overload", "case", "case_hash", "trial")
    result = []
    for key in sorted({k[:-1] for k in pairs}):
        normal = pairs.get((*key, "normal"))
        poison = pairs.get((*key, "poison"))
        require(normal and poison, "missing initialization control")
        require(all(normal[k] == poison[k] for k in
                    ("signature", "case_hash", "provider_sha256", "torch", "library")),
                "inconsistent probes")
        for field in ("target_library", "target_device"):
            require(normal.get(field) == poison.get(field), "target changed between trials")
        for field in ("case_hash", "provider_sha256", "library"):
            sha(normal[field])
        for row in (normal, poison):
            require(row["status"] in ("pass", "failed"), "unknown replay status")
            if row["status"] == "pass":
                require(int(row["elements"]) > 0 and sha(row["digest"]), "missing output")
            else:
                require(row["reason"], "unclassified reference failure")
        if normal["status"] != "pass":
            verdict = "reference_error"
        elif poison["status"] != "pass" or normal["digest"] != poison["digest"]:
            verdict = "initialization_sensitive"
        elif samples.get(key[2]) == normal["case_hash"]:
            verdict = "shared_golden_sample"
        else:
            verdict = "unpaired"
        result.append(dict(master=key[0], overload=key[1], case=key[2],
                           case_hash=normal["case_hash"], evidence=verdict))
    require(len(result) * 2 == len(pairs), "unexpected replay control")
    return result


def target_evidence(routes, measurements, platform):
    calls = index((row for row in measurements if row["device"] == platform), "case")
    libraries = {sha(r["library"]) for r in calls.values()}
    require(len(libraries) == 1, "multiple target builds")
    count = Counter()
    for (case,), sample in calls.items():
        sha(sample["case_hash"])
        require(sample["status"] == "pass" and
                all(math.isfinite(float(sample[k])) and float(sample[k]) > 0
                    for k in ("plan", "public")), "unverified target invocation")
        count[case.split("/")[0]] += 1
    by_name = defaultdict(set)
    for route in routes:
        if route["platform"] != platform:
            continue
        contract = route["contract"]
        require(contract in count, f"missing target sample for {contract}")
        by_name[contract_name(contract)].add((contract, route["schema"].split("(")[0]))
    return calls, by_name, count, libraries.pop()


def probes_by_key(rows, signatures, mapping, calls):
    samples = index(rows, "master", "overload", "case")
    identities = set()
    for (op, overload, case), row in samples.items():
        key = op, overload
        require(key in signatures, f"unknown master overload {key}")
        base = signatures[key]
        require(row["signature"] == base["master_parameters"] and
                row["master_schema"] == base["master_ATen_projection"],
                f"master signature changed for {key}")
        require(contract_name(case.split("/")[0]) in mapping[key]["next"].split(" | "),
                f"wrong target for {key}")
        require((case,) in calls and sha(row["case_hash"]) == calls[case,]["case_hash"],
                f"case fingerprint mismatch for {key}")
        identities.add((row["platform"], row["torch"], sha(row["library"])))
        sha(row["provider_sha256"])
        if row["status"] == "pass":
            require(int(row["elements"]) > 0 and sha(row["digest"]), "no output observed")
        else:
            require(row["status"] == "failed" and row["reason"], "unclassified probe result")
    require(len(identities) == 1, "mixed reference builds")
    return samples


def audit(mapping, signatures, targets, direct=None, probes=None, poisoned=None):
    mapping = index(mapping, "master", "overload")
    signatures = index(signatures, "master", "overload")
    require(mapping.keys() == signatures.keys(), "overload inventory changed")
    calls, routes, count, _ = targets
    direct = direct or {}
    by_op = Counter(k[0] for k in signatures)
    require(all(by_op[op] == 1 for op in direct), "ambiguous direct measurement")
    successes = Counter()
    errors = Counter()
    fragile = Counter()
    require((probes is None) == (poisoned is None), "missing initialization control")
    if probes is not None:
        primary = probes_by_key(probes, signatures, mapping, calls)
        stress = probes_by_key(poisoned, signatures, mapping, calls)
        require(primary.keys() == stress.keys(), "unpaired initialization probes")
        for k, row in primary.items():
            other = stress[k]
            require(all(row[field] == other[field] for field in
                        ("platform", "torch", "library", "provider_sha256")),
                    "initialization probes used different providers")
            if row["status"] != "pass":
                errors[k[:2]] += 1
            elif other["status"] != "pass" or row["digest"] != other["digest"]:
                fragile[k[:2]] += 1
            else:
                successes[k[:2]] += 1
    result = []
    for key, row in sorted(mapping.items()):
        op, overload = key
        names = row["next"].split(" | ") if row["next"] else []
        require(int(row["has_candidate"]) == bool(names), f"inconsistent projection {key}")
        matched = {route for name in names for route in routes.get(name, ())}
        positive = sum(count[contract] for contract in {v[0] for v in matched})
        base = signatures[key]
        projected = base["master_ATen_projection"]
        require(not direct.get(op) or (names == [op] and positive),
                f"direct sample is not associated with {key}")
        if errors[key] or fragile[key]:
            level = "reference_error" if errors[key] else "initialization_sensitive"
        elif direct.get(op):
            level = "paired_device_sample"
        elif successes[key]:
            level = "shared_golden_sample"
        elif positive:
            level = "target_sample_only"
        elif names:
            level = "mapping_only"
        else:
            level = "unmapped"
        result.append(dict(master=op, overload=overload, signature=base["master_parameters"],
                           master_schema=projected, target=row["next"],
                           target_schemas=" | ".join(sorted({v[1] for v in matched})),
                           same_schema_key=int(bool(projected) and any(projected == v[1] for v in matched)),
                           target_cases=positive, paired_device=direct.get(op, 0),
                           shared_golden=successes[key], reference_error=errors[key],
                           initialization_sensitive=fragile[key], evidence=level))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("mapping", "signatures", "routes", "measurements", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--bindings", type=Path,
                        help="independently parsed master declarations and schema keys (JSON)")
    parser.add_argument("--direct-log", type=Path)
    parser.add_argument("--reference-version", default="master")
    parser.add_argument("--candidate-version", default="next")
    parser.add_argument("--probes", type=Path)
    parser.add_argument("--poisoned", type=Path)
    args = parser.parse_args()
    if bool(args.probes) != bool(args.poisoned):
        parser.error("--probes and --poisoned must be supplied together")
    target = target_evidence(read_csv(args.routes), read_csv(args.measurements), args.platform)
    direct = None
    if args.direct_log:
        with args.direct_log.open(encoding="utf-8") as stream:
            direct = direct_samples(stream, args.reference_version, args.candidate_version, target[-1])
    signatures = read_csv(args.signatures)
    if args.bindings:
        verify_signatures(signatures, json.loads(args.bindings.read_text(encoding="utf-8")))
    result = audit(read_csv(args.mapping), signatures, target, direct,
                   read_csv(args.probes) if args.probes else None,
                   read_csv(args.poisoned) if args.poisoned else None)
    with args.output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    print(json.dumps(Counter(r["evidence"] for r in result), sort_keys=True))


if __name__ == "__main__":
    main()
