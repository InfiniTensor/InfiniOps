"""Validate the full source distribution, independently of one SDK selection."""
import argparse
import csv
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile

import assemble_providers
import generate_contracts as contracts
import generate_suites as suites
import generate_tuning_codec

ROOT = Path(__file__).resolve().parents[1]


def check_suite(old, new, path):
    # Generated suites already have a digest over the expanded reference data.
    if "generator" in old:
        if old != new:
            raise ValueError(f"released fixture recipe changed: {path}")
        return
    def metadata(suite):
        return {k: v for k, v in suite.items() if k != "cases"}

    if metadata(old) != metadata(new):
        raise ValueError(f"released suite binding changed: {path}")
    now = {case["name"]: contracts.canonical_contract(case) for case in new["cases"]}
    for case in old["cases"]:
        if now.get(case["name"]) != contracts.canonical_contract(case):
            raise ValueError(f"released case changed or missing: {path}/{case['name']}")


def compare_release(revision):
    # Read data only. Never execute a previous revision's generators or build files.
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("expected a full release commit")
    data = subprocess.check_output(["git", "archive", revision, "contracts", "suites",
                                    "legacy/lm/mappings", "legacy/lm/additions", "legacy/lm/extensions",
                                    "legacy/lm/legacy-dispatch.json"], cwd=ROOT)
    checked = set()
    with tarfile.open(fileobj=io.BytesIO(data)) as files:
        for entry in files:
            if not entry.isfile() or not entry.name.endswith(".json"):
                continue
            path = Path(entry.name)
            old = json.loads(files.extractfile(entry).read())
            new = contracts.read_json(ROOT / path)
            if path == Path("legacy/lm/legacy-dispatch.json"):
                if any(new.get(k) != v for k, v in old.items()):
                    raise ValueError("released legacy dispatch changed")
            elif path.parts[0] != "suites":
                if path.parts[0] == "contracts":
                    old, new = contracts.expand_rule(old), contracts.expand_rule(new)
                if contracts.canonical_contract(old) != contracts.canonical_contract(new):
                    raise ValueError(f"released contract changed: {path}, add a version instead")
            else:
                check_suite(old, new, path)
            checked.add(path)
    pairs = {folder: {p.parts[1:] for p in checked if p.parts[0] == folder}
             for folder in ("contracts", "suites")}
    if not pairs["contracts"] or pairs["contracts"] != pairs["suites"]:
        raise ValueError("incomplete release catalog")
    return len(checked)


def registrations(catalog):
    # Source references include child/dependency contracts. Only the installed
    # registry can enumerate the runtime provider IDs selected by a recipe.
    cpp = {spec["cpp_name"]: k for k, spec in catalog.items()}
    keys = {contracts.contract_key(spec): k for k, spec in catalog.items()}
    mapped = {}
    for path in (ROOT / "legacy/lm/mappings").glob("*.json"):
        entry = contracts.read_json(path)
        if "contract" in entry:
            mapped[entry["public_class"]] = keys[contracts.contract_key(entry["contract"])]
        elif not entry.get("declaration_only"):
            raise ValueError(f"legacy mapping has no contract: {path}")
    for path in (ROOT / "legacy/lm/additions").glob("*.json"):
        entry = contracts.read_json(path)
        if not entry.get("declaration_only") and not any(
                spec["id"] == entry.get("contract") for spec in catalog.values()):
            raise ValueError(f"legacy addition has no matching contract: {path}")
    providers = ROOT / "providers"
    packages = {p.parent: p for p in providers.rglob("provider-package.cmake")}
    retained = {}
    for aliases in providers.rglob("ops/compat.txt"):
        for name in aliases.read_text(encoding="utf8").splitlines():
            source = aliases.parent / name
            retained[source] = source.parent.name
    for file in sorted(providers.rglob("*")):
        if file.suffix not in {".cc", ".cpp", ".cxx", ".cu", ".hip", ".mlu"}:
            continue
        registration = assemble_providers.registration(file)
        if registration is None:
            continue
        text = file.read_text(encoding="utf-8-sig")
        package = next((p for p in file.parents if p in packages), None)
        names = {cpp[n] for n in re.findall(r"\bcontracts::(\w+)", text) if n in cpp}
        names.update(mapped[n] for n in re.findall(r"\b(\w+)CanonicalMapping\b", text) if n in mapped)
        basis = "reference"
        if package and package.name == "ops" and file.parent.parent.parent == package:
            leaf = file.parent.relative_to(package).as_posix()
            if leaf not in catalog or (names and leaf not in names):
                raise ValueError(f"implementation path does not match contract: {file}")
            compatible = retained.pop(file, None)
            if compatible and not registration[0]:
                raise ValueError(f"missing preserved registration name: {file}")
            names, basis = {leaf}, "compat-tree" if compatible else "tree"
        if not names and package:
            cmake = packages[package].read_text(encoding="utf-8")
            names = set(re.findall(r"(?<![-/\w.])([a-z_0-9]+/[a-z_0-9]+)\b", cmake)) & catalog.keys()
            basis = "package"
        if not names:
            raise ValueError(f"registration has no contract reference: {file}")
        yield (file.relative_to(ROOT).as_posix(), registration[0] or "automatic",
               basis, sorted(names))
    if retained:
        raise ValueError(f"missing preserved implementations: {list(retained)}")


def check(output=None):
    paths = sorted((ROOT / "contracts").rglob("*.json"))
    catalog = {p.relative_to(ROOT / "contracts").with_suffix("").as_posix(): spec
               for p, spec in zip(paths, contracts.load_catalog(paths))}
    pairs = [ROOT / "suites" / (name + ".json") for name in catalog]
    if not catalog or set(pairs) != set((ROOT / "suites").rglob("*.json")):
        raise ValueError("expected one same-path suite per public contract")
    rows = []
    for (name, spec), path in zip(catalog.items(), pairs):
        suite = suites.read_suite(path)
        key = contracts.contract_key(spec)
        if suite["contract"] != key or not any("expect_reject" not in case for case in suite["cases"]):
            raise ValueError(f"wrong suite binding or missing positive case: {name}")
        rule = spec["rule"]
        if isinstance(rule, dict) and not (ROOT / "include" / rule["header"]).is_file():
            raise ValueError(f"missing public rule: {name}")
        generate_tuning_codec.generate(spec)
        rows.append((key, name, ",".join(spec["dtypes"]), len(suite["cases"]),
                     suite.get("external_driver", suite.get("component", {}).get("format", "flat"))))
    with tempfile.TemporaryDirectory() as work:
        suites.generate(paths, pairs, None, runner_output_dir=Path(work))
    sources = list(registrations(catalog))
    missing = set(catalog) - {name for _, _, _, names in sources for name in names}
    if missing:
        raise ValueError(f"contracts without a registration source: {sorted(missing)}")
    if output:
        output.mkdir(exist_ok=True, parents=True)
        with (output / "operators.tsv").open("w", newline="", encoding="utf8") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(("key", "path", "dtype_domain", "cases", "fixture", "registration_sources"))
            for row in rows:
                writer.writerow((*row, ";".join(p for p, _, _, names in sources if row[1] in names)))
        with (output / "registrations.tsv").open("w", newline="", encoding="utf8") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(("source", "anchor", "basis", "contract_references"))
            writer.writerows((p, a, b, ";".join(names)) for p, a, b, names in sources)
    print(f"contracts={len(rows)} suites={len(pairs)} cases={sum(r[3] for r in rows)} "
          f"registration_sources={len(sources)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.baseline:
        print(f"protected_files={compare_release(args.baseline)}")
    check(args.output)
