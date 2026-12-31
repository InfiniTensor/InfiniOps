"""Derive target-specific dtype restrictions from complete, paired device probes."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runner_codegen import canonical_case_hash


def mutation_profile(pack, log, library):
    if not re.fullmatch("[0-9a-f]{64}", library):
        raise ValueError("expected a SHA256 library fingerprint")
    manifest = json.loads((pack / "manifest.json").read_text())
    if not manifest.get("trial"):
        raise ValueError("probe requires the original trial")
    tests = {}
    for name, schema in manifest["generated"].items():
        suite = json.loads((pack / "suites/functional" / (name + ".json")).read_text())
        cid = suite["contract"]
        if not cid.endswith(":Tensor.inplace"):
            continue
        for case in suite["cases"]:
            key = cid + "/" + case["name"]
            tests[key] = (schema, case["self"]["dtype"], canonical_case_hash(cid, case),
                          bool(case.get("expect_reject")))
    if not tests:
        raise ValueError("empty precision probe")
    explicit = False
    observations = {}
    for line in log:
        if not line.startswith("{"):
            continue
        row = json.loads(line)
        if row.get("record") == "run_manifest":
            explicit = row.get("explicit_stream") is True
        key = row.get("case")
        if key not in tests:
            continue
        schema, dtype, digest, negative = tests[key]
        entry = row.get("entry")
        if (not explicit or row.get("case_hash") != digest or row.get("device") != manifest["device"]
                or row.get("build_expected_sdk", {}).get("sha256") != library
                or entry not in ("provider", "functional_default") or (key, entry) in observations):
            raise ValueError("invalid probe identity: " + key)
        if entry == "provider" and row.get("provider") != "aten." + key.split("/")[0]:
            raise ValueError("unexpected provider")
        status = row["status"]
        if status != ("expected_rejection" if negative else "pass"):
            reason = row.get("reason", "")
            # An explicit dtype diagnostic is admissible. Unknown execution errors
            # (including allocation or stream failures) invalidate the whole probe.
            type_name = {"float64": "double", "float32": "float", "float16": "half"}.get(dtype, dtype)
            diagnostic = re.search(
                rf"not implemented for (?:dt_)?(?:{re.escape(dtype)}|{re.escape(type_name)})\b",
                reason, re.IGNORECASE)
            if negative or status != "fail" or not ("golden mismatch" in reason or diagnostic):
                raise ValueError("unclassified probe failure: " + key)
        observations[key, entry] = status
    blocked = {}
    for key, (schema, dtype, _, negative) in tests.items():
        results = {observations.get((key, entry)) for entry in ("provider", "functional_default")}
        if len(results) != 1 or None in results:
            raise ValueError("missing or conflicting probe results: " + key)
        if not negative and "fail" in results:
            blocked.setdefault(schema, set()).add(dtype)
    return dict(device=manifest["device"], torch=manifest["torch"], probe_library=library,
                blocked={s: sorted(types) for s, types in sorted(blocked.items())})


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("library")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.log.open() as log:
        profile = mutation_profile(args.pack, log, args.library)
    args.output.write_text(json.dumps(profile, indent=2, sort_keys=True) + "\n")
