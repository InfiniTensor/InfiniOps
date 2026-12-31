"""Compare build-time provider decisions with direct native runner observations."""

import argparse
import hashlib
import json
from pathlib import Path


def observations(device, logs):
    """Collect direct hits from completed runs only. A miss is not proof of absence."""
    providers = {}
    for path in logs:
        pending = None
        completed = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.startswith('{"'):
                continue
            row = json.loads(line)
            kind = row.get("record")
            if kind == "run_manifest":
                if pending is not None or row.get("explicit_stream") is not True:
                    raise ValueError(f"{path}: incomplete run or implicit stream")
                pending = []
            elif kind == "run_summary":
                if pending is None or row["status"] not in ("development_pass", "pass"):
                    raise ValueError(f"{path}: missing manifest or failed validation")
                for key, provider in pending:
                    providers.setdefault(key, set()).add(provider)
                pending = None
                completed += 1
            elif pending is not None and "case" in row:
                if row["device"] != device or row["status"] not in ("pass", "expected_rejection", "not_qualified"):
                    raise ValueError(f"{path}: wrong device or failed case {row['case']}")
                if row["status"] == "pass" and row["entry"] == "provider" and row.get("provider"):
                    pending.append(((row["case"], row["case_hash"]), row["provider"]))
        if not completed or pending is not None:
            raise ValueError(f"{path}: no complete validation")
    return providers


def coverage(manifest, suites, logs):
    hits = observations(manifest["device"], logs)
    emitted = {key for unit in manifest["generated"] for key in unit["contracts"]}
    result = {}
    for key in sorted(emitted | manifest["skipped"].keys()):
        suite = json.loads((suites / (key + ".json")).read_text(encoding="utf-8"))
        contract = suite["contract"]
        cases = {}
        for group in ("cases", "shared_cases", "session_cases"):
            for case in suite.get(group, []):
                if case.get("expect_reject"):
                    continue
                payload = json.dumps(dict(contract=contract, case=case), ensure_ascii=False,
                                     sort_keys=True, separators=(",", ":"))
                digest = hashlib.sha256(payload.encode()).hexdigest()
                name = case["name"]
                cases[name] = sorted(hits.get((contract + "/" + name, digest), ()))
        result[key] = dict(emitted=key in emitted, skipped=manifest["skipped"].get(key),
                           positive_cases=cases, complete=bool(cases) and all(cases.values()))
    return dict(device=manifest["device"], metadata=manifest["metadata"], mappings=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--suites", type=Path, required=True, help="normalized tensor_cases directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strict", action="store_true", help="fail if a positive case lacks a direct hit")
    parser.add_argument("logs", type=Path, nargs="+", help="explicit-stream native validation logs")
    args = parser.parse_args()
    result = coverage(json.loads(args.manifest.read_text(encoding="utf-8")), args.suites, args.logs)
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    missing = [k for k, v in result["mappings"].items() if not v["complete"]]
    print(f"{result['device']}: {len(result['mappings'])} mappings, {len(missing)} incomplete", *missing)
    if args.strict and missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
