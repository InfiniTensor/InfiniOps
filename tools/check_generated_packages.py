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
from aten_pack.metadata import Rules
from aten_pack.samples import canonical, concrete_schema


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


def relation_coverage(plan, spec, suite):
    """Separate declared checks, fixture diversity and actual on-device evidence."""
    layouts, attributes = set(), set()
    observed = {slot: {"empty": False, "list_lengths": set()} for slot in plan.outputs}
    for case in suite["cases"]:
        if "expect_reject" in case:
            continue
        attributes.add(canonical(case.get("attributes", {})))
        layout = {}
        for slot in [*plan.inputs, *plan.outputs]:
            value = case[slot]
            tensors = value if isinstance(value, list) else [value]
            if slot in plan.inputs:
                layout[slot] = [None if t is None else [t["shape"], t.get("strides")] for t in tensors]
            else:
                if isinstance(value, list):
                    observed[slot]["list_lengths"].add(len(value))
                if any(t is not None and 0 in t["shape"] for t in tensors):
                    observed[slot]["empty"] = True
        layouts.add(canonical(layout))
    roles = spec.get("functional", {})
    outputs = {}
    for slot in plan.outputs:
        outputs[slot] = {
            "shape_relation": slot in plan.shapes,
            "dtype_relation": slot in plan.types,
            "permits_empty": slot in roles.get("empty_outputs", []),
            "empty_fixture": observed[slot]["empty"],
            "list_lengths": sorted(observed[slot]["list_lengths"]),
        }
    return {"outputs": outputs, "positive_input_layouts": len(layouts),
            "positive_attributes": len(attributes), "required": roles.get("required", []),
            "uses_rng": roles.get("uses_rng"), "alias_policy": spec.get("output_aliasing")}


def interface_fingerprint(spec):
    """Drop per-target capabilities, retain the public ABI and rule version."""
    public = {k: v for k, v in spec.items() if k not in {"dtypes", "devices"}}
    if isinstance(spec["rule"], dict):
        public["rule"] = {k: v for k, v in spec["rule"].items() if k != "header"}
    if "aten::" in public.get("semantics", ""):
        public["semantics"] = concrete_schema(public["semantics"])
    return hashlib.sha256(canonical(public).encode()).hexdigest()


def compare(current, reference):
    """A missing binding is an availability gap, not a conflicting contract."""
    def inventory(report):
        rows = [r for package in report["packages"] for r in package["checks"]]
        keys = {r["contract"]: r for r in rows}
        if len(keys) != len(rows) or len(rows) != report["contracts"]:
            raise ValueError("ambiguous or incomplete comparison inventory")
        return keys

    new, base = inventory(current), inventory(reference)
    common = sorted(new.keys() & base.keys())
    if not common:
        raise ValueError("comparison reports share no contract keys")
    drift, capabilities, equivalent = [], [], []
    for key in common:
        a, b = base[key], new[key]
        if a["interface_sha256"] != b["interface_sha256"]:
            drift.append(key)
        elif a["dtypes"] != b["dtypes"]:
            capabilities.append(dict(contract=key, reference=a["dtypes"], current=b["dtypes"]))
        elif a["sha256"] != b["sha256"]:
            equivalent.append(key)
    return dict(reference=reference["identity"], common=len(common),
                missing=sorted(base.keys() - new.keys()), additional=sorted(new.keys() - base.keys()),
                interface_drift=drift, dtype_changes=capabilities, equivalent_declarations=equivalent)


def inspect(root, path, spec, schema=None):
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
    negatives = sorted(case["name"] for case in suite["cases"] if case.get("expect_reject"))
    coverage = None
    validation = "custom"
    if isinstance(rule, dict) and "::rules::dense::validate_" in rule["symbol"]:
        source = (root / "include" / rule["header"]).read_text()
        if not isinstance(schema, str) or rule["version"] != 2:
            notes.append(f"missing versioned functional metadata: {name}")
        else:
            plan = Rules(declaration, schema)
            coverage = relation_coverage(plan, spec, suite)
            validation = "static_relations" if plan.checks else "deferred_relations"
            if plan.checks and "\n  ".join(plan.checks) not in source:
                notes.append(f"stale functional metadata checks: {name}")
            baseline = next(c for c in suite["cases"] if "expect_reject" not in c)
            required = {"cases": [baseline]}
            plan.negatives(declaration, required)
            for bad in required["cases"][1:]:
                if bad not in suite["cases"]:
                    notes.append(f"missing semantic rejection: {name}/{bad['name']}")
    for check in (catalog.check_authored_coverage, catalog.check_dtype_fixtures):
        try:
            check(name, spec, suite)
        except ValueError as exc:
            notes.append(str(exc))
    return {
        "contract": key,
        "path": path.as_posix(),
        "interface_sha256": interface_fingerprint(spec),
        "dtypes": sorted(spec["dtypes"]),
        "negative_cases": negatives,
        "validation": validation,
        "relation_coverage": coverage,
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
        schemas = manifest["generated"] if isinstance(manifest["generated"], dict) else {}
        packages.append((root, relative, anchors, schemas))
        paths.extend(root / "contracts" / p for p in relative)
        tests.extend(root / "suites" / p for p in relative)
    # Reject collisions with built-in C++ names, generated entry points and keys.
    builtins = sorted((catalog.ROOT / "contracts").rglob("*.json"))
    specs = iter(contracts.load_catalog(paths + builtins)[:len(paths)])
    if paths:
        with tempfile.TemporaryDirectory() as tmp:
            suites.generate(paths, tests, None, runner_output_dir=Path(tmp))
    results = []
    for root, relative, anchors, schemas in packages:
        checks = [inspect(root, path, next(specs), schemas.get(path.stem)) for path in relative]
        results.append({"root": str(root), "anchors": anchors, "checks": checks})
    gaps = sum(bool(row["findings"]) for package in results for row in package["checks"])
    return {"identity": identities, "contracts": len(paths), "with_findings": gaps,
            "packages": results}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packages", type=Path, nargs="+", help="generated package roots for one SDK")
    parser.add_argument("--output", type=Path, help="write the per-contract JSON report")
    parser.add_argument("--compare", type=Path, action="append", default=[],
                        help="compare public declarations with a prior audit JSON (repeatable)")
    args = parser.parse_args(argv)
    if args.output and args.output.resolve() in {p.resolve() for p in args.compare}:
        parser.error("do not overwrite comparison inputs")
    if args.output and any(root.resolve() in args.output.resolve().parents for root in args.packages):
        parser.error("write the report outside the audited packages")
    try:
        result = audit(args.packages)
        result["comparisons"] = [compare(result, contracts.read_json(p)) for p in args.compare]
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
    for item in result["comparisons"]:
        print(f"reference={item['reference']} common={item['common']} "
              f"interface_drift={len(item['interface_drift'])} dtype_changes={len(item['dtype_changes'])}")
        for key in item["interface_drift"]:
            print(f"incompatible public declaration: {key}", file=sys.stderr)
    return int(bool(result["with_findings"] or any(c["interface_drift"] for c in result["comparisons"])))


if __name__ == "__main__":
    sys.exit(main())
