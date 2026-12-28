"""Rebuild a trial package's dtype domains after qualification of a composed pack.

Run qualify.py on the original trial, then pass its JSON here. Rebuild the
library and qualify the new trial independently before using certify().
"""
import argparse
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aten_pack.qualify import checksum, verify_screen
from runner_codegen import canonical_case_hash


def _write(path, data):
    path.write_text(json.dumps(data, sort_keys=True, allow_nan=False) + "\n")


def _uses(value, dtype):
    if isinstance(value, list):
        return any(_uses(item, dtype) for item in value)
    if isinstance(value, dict):
        if "dtype" in value:
            return value["dtype"] == dtype
        return any(_uses(item, dtype) for item in value.values())
    return False


def _restrict(root, manifest, evidence):
    rejected = evidence["failed_precision"]
    if rejected.keys() - manifest["generated"].keys():
        raise ValueError("unknown contract in failed precision evidence")
    excluded = manifest.setdefault("excluded_precision_cases", {})
    for name, result in evidence["qualified"].items():
        suite_file = root / f"suites/functional/{name}.json"
        suite = json.loads(suite_file.read_text())
        key = suite["contract"]
        failures = rejected.get(name, {})
        dropped = {"dense_" + dt: dt for dt in failures}
        retained = [case for case in suite["cases"] if case["name"] not in dropped]
        expected = {key + "/" + case["name"] for case in retained if not case.get("expect_reject")}
        if (not expected or expected != result["cases"].keys() or
                len(retained) + len(dropped) != len(suite["cases"]) or
                not any(case.get("expect_reject") for case in retained)):
            raise ValueError(f"inconsistent case evidence for {name}")
        if not failures:
            continue
        probes = manifest["precision"][name]
        spec_file = root / f"contracts/functional/{name}.json"
        spec = json.loads(spec_file.read_text())
        for case in suite["cases"]:
            if case["name"] not in dropped:
                continue
            dt = dropped[case["name"]]
            if (probes.get(dt) != "added" or dt not in spec["dtypes"] or
                    case.get("expect_reject") or not _uses(case, dt)):
                raise ValueError(f"invalid optional precision probe for {name}: {dt}")
            # A contract-wide dtype removal cannot preserve a mandatory index,
            # accumulator or result of the same type. Do not silently retain it.
            if _uses(retained, dt):
                raise ValueError(f"retained fixture still requires {dt} for {name}")
            spec["dtypes"].remove(dt)
            probes[dt] = "target rejected: " + failures[dt]
            excluded[key + "/" + case["name"]] = dict(
                dtype=dt, case_hash=canonical_case_hash(key, case), reason=failures[dt],
                package=evidence["package"], library=evidence["library"])
        suite["cases"] = retained
        _write(suite_file, suite)
        _write(spec_file, spec)


def narrow(package, evidence, destination):
    """Only remove independently probed extensions. Never promote a trial."""
    if destination.exists():
        raise FileExistsError(destination)
    if package.resolve() in destination.resolve().parents:
        raise ValueError("destination must be outside the trial")
    manifest = json.loads((package / "manifest.json").read_text())
    if (manifest.get("trial") is not True or "tested_package" in manifest or "tested_library" in manifest or
            not re.fullmatch("[0-9a-f]{64}", evidence.get("library", "")) or
            any(manifest[k] != evidence.get(k) for k in ("device", "torch", "unavailable"))):
        raise ValueError("expected a trial and matching target evidence")
    if (not manifest["generated"] or evidence.get("failed") != {} or
            manifest["generated"].keys() != evidence["qualified"].keys()):
        raise ValueError("base contracts must pass before narrowing precision")
    verify_screen(package, evidence)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp) / "pack"
        shutil.copytree(package, root)
        if checksum(root) != evidence["package"]:
            raise ValueError("trial differs from the tested package")
        _restrict(root, manifest, evidence)
        _write(root / "manifest.json", manifest)
        root.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("package", "evidence", "destination"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    narrow(args.package, json.loads(args.evidence.read_text()), args.destination)
