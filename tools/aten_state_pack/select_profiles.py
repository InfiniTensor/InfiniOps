"""Generate a new state trial for complete, successful dtype combinations."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aten_pack.qualify import certify, checksum
from aten_state_pack.generate import catalogue, dispatch_key, generate, profile, write_json
from aten_state_pack.probe_storage import mismatches
from runner_codegen import canonical_case_hash


def narrow(source, log, dest, *, sha256=None, storage=None):
    """Use one trusted trial run. Rebuild and requalify the resulting package."""
    manifest = json.loads((source / "manifest.json").read_text())
    device, sdk = manifest["device"], manifest["torch"]
    key = dispatch_key(device)
    dispatch = dict(device=device, torch=sdk,
                    registrations={s: [key] for s in manifest["generated"].values()})
    original = checksum(source)
    with TemporaryDirectory() as d:
        generate(Path(d), dispatch)
        if checksum(Path(d)) != original:
            raise ValueError("trial does not match current state generator")

    expected, allowed, failed = {}, {}, {}
    for name in manifest["generated"]:
        row = catalogue()[name]
        suite = json.loads((source / f"suites/functional/{name}.json").read_text())
        allowed[name], failed[name] = set(), set()
        for sample in suite["cases"]:
            combo = profile(row, sample)
            reject = bool(sample.get("expect_reject"))
            if not reject:
                allowed[name].add(combo)
            case = suite["contract"] + "/" + sample["name"]
            if case in expected:
                raise ValueError("duplicate fixture")
            expected[case] = name, combo, reject, canonical_case_hash(suite["contract"], sample)

    text = log.read_text()
    signatures = re.findall(r"^CANONICAL (\S+) (\S+) ([a-f0-9]{64})$", text, re.M)
    if signatures:
        if len(signatures) != 1 or signatures[0][0] != sdk or sha256 not in (None, signatures[0][2]):
            raise ValueError("inconsistent target identity")
        sha256 = signatures[0][2]
    if not re.fullmatch("[a-f0-9]{64}", sha256 or "") or not expected:
        raise ValueError("missing target identity or empty package")

    run, seen = False, set()
    for line in text.splitlines():
        if re.search(r"fall(?:s|ing)?[ -]?back.*?\bCPU\b|\bCPU\b.*?fallback", line, re.I):
            raise ValueError("CPU fallback requires review")
        if run and "Casting input of dtype" in line:
            raise ValueError("backend dtype narrowing requires review")
        if not line.lstrip().startswith('{"'):
            continue
        r = json.loads(line)
        if r.get("record") == "run_manifest":
            if run or (device != "cpu" and not r.get("explicit_stream")):
                raise ValueError("invalid stream or multiple runs")
            run = True
        case = r.get("case")
        if case not in expected:
            continue
        name, combo, reject, digest = expected[case]
        entry = r.get("entry")
        if (not run or r.get("case_hash") != digest or r.get("device") != device or
                r.get("build_expected_sdk", {}).get("sha256") != sha256 or
                entry not in ("provider", "functional_default") or (case, entry) in seen or
                (entry == "provider" and r.get("provider") != "aten." + case.split("/")[0])):
            raise ValueError("inconsistent state evidence")
        if entry == "functional_default":
            if r.get("provider") not in ("policy_default", ""):
                raise ValueError("substituted functional provider")
            if r.get("status") == "pass" and r.get("provider") != "policy_default":
                raise ValueError("missing functional default record")
        seen.add((case, entry))
        if reject:
            if r.get("status") != "expected_rejection":
                raise ValueError("state rejection failed")
        elif r.get("status") != "pass":
            if r.get("status") != "fail":
                raise ValueError("inconclusive state probe")
            failed[name].add(combo)
    if len(seen) != 2 * len(expected):
        raise ValueError("incomplete paired probes")
    if storage is not None:
        # A separate transfer probe can only veto profiles. It can never
        # establish kernel support, override a failure or fill a missing run.
        if not signatures:
            raise ValueError("storage qualification needs a device banner")
        probe_device = signatures[0][1]
        raw = storage.read_bytes()
        blocked = mismatches(json.loads(raw), sdk, probe_device)
        for name, combos in allowed.items():
            failed[name].update(c for c in combos if blocked.intersection(c))
        manifest.update(storage_probe=hashlib.sha256(raw).hexdigest(),
                        storage_exclusions=sorted(blocked))
    selected = {n: allowed[n] - failed[n] for n in allowed}
    if not all(selected.values()):
        raise ValueError("empty state dtype coverage")
    generate(dest, dispatch, selected)
    manifest.update(allowed_profiles={n: sorted(v) for n, v in selected.items()},
                    failed_profiles={n: sorted(v) for n, v in failed.items()},
                    probe_library=sha256, probe_package=original)
    write_json(dest / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for part in ("source", "log", "dest"):
        parser.add_argument(part, type=Path)
    parser.add_argument("--sha256", help="source trial library digest, required without a CANONICAL log record")
    parser.add_argument("--storage", type=Path, help="additional target dtype transfer vetoes")
    parser.add_argument("--evidence", type=Path, help="qualification of the rebuilt narrowed package")
    args = parser.parse_args()
    result = narrow(args.source, args.log, args.dest, sha256=args.sha256, storage=args.storage)
    if args.evidence:
        certify(args.dest, json.loads(args.evidence.read_text()))
    print(result["failed_profiles"])
