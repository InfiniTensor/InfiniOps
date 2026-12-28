"""Audit a single SDK assembly's generated contract packages without importing them.

Uses the same contract, suite, registration and tuning parsers as the source
catalog. Output concerns declarations and fixtures only. SDK qualification
still requires actual execution on the target with the intended provider.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

import assemble_providers
import check_operator_catalog as catalog
import dtype_variants
import generate_contracts as contracts
import generate_suites as suites
import generate_tuning_codec


def declarations(root):
    """Match the external package inventory to its on-disk declarations."""
    manifest = contracts.read_json(root / "manifest.json")
    if not isinstance(manifest, dict):
        raise ValueError(f"{root}: manifest must be an object")
    names = manifest.get("generated")
    if (not isinstance(names, (list, dict)) or not all(isinstance(x, str) for x in names)
            or len(names) != len(set(names))):
        raise ValueError(f"{root}: expected unique generated names")
    paths = sorted(p.relative_to(root / "contracts") for p in (root / "contracts").rglob("*.json"))
    tests = {p.relative_to(root / "suites") for p in (root / "suites").rglob("*.json")}
    if set(paths) != tests:
        raise ValueError(f"{root}: expected one same-path suite per declaration")
    if len(paths) != len(names) or {p.stem for p in paths} != set(names):
        raise ValueError(f"{root}: generated manifest differs from declarations")
    if not paths and not (manifest.get("unavailable") or manifest.get("skipped")):
        raise ValueError(f"{root}: empty manifest without excluded candidates")
    return manifest, paths


def registrations(root):
    for source in sorted((root / "providers").rglob("*")):
        if source.suffix in (".cc", ".cpp", ".cxx", ".cu") and source.is_file():
            anchor = assemble_providers.parse_anchor(source, source.read_text(encoding="utf-8-sig"))
            if anchor:
                # Only GROUP has a global symbol. Leaf anchors have a source
                # identity and must not be collapsed into one None symbol.
                yield anchor[0], source.relative_to(root).as_posix()


def fixtures(spec, suite):
    """Inspect each tensor slot separately, including optional, list and output slots."""
    cases = suite["cases"] + suite.get("session_cases", [])
    shared = suite.get("shared_cases", [])
    probes = dtype_variants.additional_cases(spec, cases, shared_cases=shared)
    slots = defaultdict(set)
    for case in cases + shared + probes:
        if "expect_reject" in case:
            continue
        for field in spec["tensors"]:
            name = field["name"]
            value = case[name]
            if value is not None:
                for tensor in value if field.get("list") else [value]:
                    slots[name].add(tensor.get("dtype", "float32"))
    return {
        "positives": sum("expect_reject" not in case for case in cases + shared),
        "contract_rejections": sum(case.get("expect_reject") == "contract"
                                   for case in suite["cases"] + shared),
        "slots": {field["name"]: {"access": field["access"], "types": sorted(slots[field["name"]])}
                  for field in spec["tensors"]},
        "unobserved_storage": sorted(set(spec["dtypes"]).difference(*slots.values())),
    }


def inspect(root, path, spec):
    key = contracts.contract_key(spec)
    name = spec["functional_name"]
    if path.stem != name or re.search(r"_v[0-9]+$", name):
        raise ValueError(f"{path}: expected canonical functional name")
    declaration = contracts.read_json(root / "contracts" / path)
    if not ({"signature", "elementwise"} & declaration.keys()):
        raise ValueError(f"{path}: expected signature or elementwise")
    rule = spec["rule"]
    if isinstance(rule, dict):
        header = Path(rule["header"])
        if header.is_absolute() or ".." in header.parts or not any(
                (base / "include" / header).is_file() for base in (root, catalog.ROOT)):
            raise ValueError(f"{path}: missing rule header {header}")
    suite = suites.read_suite(root / "suites" / path)
    if suite["contract"] != key or suite.get("component") != suites.PORTABLE_CASES:
        raise ValueError(f"{path}: expected tensor_cases for {key}")
    if not any("expect_reject" not in case for case in suite["cases"]):
        raise ValueError(f"{path}: missing mandatory positive case")
    generate_tuning_codec.generate(spec)
    notes = []
    for check in (catalog.check_authored_coverage, catalog.check_dtype_fixtures):
        try:
            check(name, spec, suite)
        except ValueError as exc:
            notes.append(str(exc))
    return {
        "contract": key,
        "path": path.as_posix(),
        "sha256": hashlib.sha256(contracts.canonical_contract(spec).encode()).hexdigest(),
        **fixtures(spec, suite),
        "findings": notes,
    }


def audit(roots):
    if not roots:
        raise ValueError("no packages selected")
    packages = []
    paths, tests = [], []
    identities = {}
    symbols = set()
    for root in roots:
        manifest, relative = declarations(root)
        for field in ("device", "torch"):
            if field in manifest:
                value = manifest[field]
                if (not isinstance(value, str) or not value.strip()
                        or identities.setdefault(field, value) != value):
                    raise ValueError(f"{root}: missing or conflicting {field} identity")
        anchors = []
        for symbol, source in registrations(root):
            if symbol:
                if symbol in symbols:
                    raise ValueError(f"{root}: duplicate registration anchor {symbol}")
                symbols.add(symbol)
            anchors.append(symbol or source)
        if relative and (not anchors or not (root / "provider-package.cmake").is_file()):
            raise ValueError(f"{root}: missing source package or registration")
        packages.append((root, relative, anchors))
        paths.extend(root / "contracts" / p for p in relative)
        tests.extend(root / "suites" / p for p in relative)
    # Reject collisions with built-in C++ names, generated entry points and keys.
    builtins = sorted((catalog.ROOT / "contracts").rglob("*.json"))
    specs = iter(contracts.load_catalog(paths + builtins)[:len(paths)])
    if paths:
        with tempfile.TemporaryDirectory() as tmp:
            suites.generate(paths, tests, None, runner_output_dir=Path(tmp))
    results = []
    for root, relative, anchors in packages:
        checks = [inspect(root, path, next(specs)) for path in relative]
        results.append({"root": str(root), "anchors": anchors, "checks": checks})
    gaps = sum(bool(row["findings"]) for package in results for row in package["checks"])
    return {"identity": identities, "contracts": len(paths), "with_findings": gaps,
            "packages": results}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packages", type=Path, nargs="+", help="generated package roots for one SDK")
    parser.add_argument("--output", type=Path, help="write the per-contract JSON report")
    args = parser.parse_args(argv)
    if args.output and any(root.resolve() in args.output.resolve().parents for root in args.packages):
        parser.error("write the report outside the audited packages")
    try:
        result = audit(args.packages)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    else:
        for package in result["packages"]:
            for row in package["checks"]:
                for note in row["findings"]:
                    print(f"{package['root']}/{row['path']}: {note}", file=sys.stderr)
    print(f"contracts={result['contracts']} with_findings={result['with_findings']}")
    return int(bool(result["with_findings"]))


if __name__ == "__main__":
    sys.exit(main())
