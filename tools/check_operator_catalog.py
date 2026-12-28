"""Validate the full source distribution, independently of one SDK selection."""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile

import assemble_providers
import device_catalog
import dtype_variants
import generate_contracts as contracts
import generate_suites as suites
import generate_tuning_codec
import generate_providers

ROOT = Path(__file__).resolve().parents[1]


def released_suite(old, new, spec, path):
    """Decode only archived fixture conventions. The live runner never imports this code."""
    if "generator" in old and "contract" not in old:
        # The original digest covered the ordered contract, oracle and cases.
        # Recreate those exact bytes with today's data, never archived Python.
        original = dict(contract=new["contract"], component=new.get("oracle"), cases=new["cases"])
        raw = (json.dumps(original, indent=2, allow_nan=False) + "\n").encode()
        if hashlib.sha256(raw).hexdigest() != old["sha256"]:
            raise ValueError(f"released fixture recipe changed: {path}")
        old = {**original, **{k: v for k, v in old.items() if k not in ("generator", "sha256")}}
    elif "generator" in old:
        raw = (json.dumps(new["cases"], indent=2, allow_nan=False) + "\n").encode()
        if hashlib.sha256(raw).hexdigest() != old["sha256"]:
            raise ValueError(f"released fixture recipe changed: {path}")
        old = dict(old, cases=new["cases"])
        del old["generator"], old["sha256"]
    if "oracle" in old or new.get("component") != suites.PORTABLE_CASES:
        return old
    original = old.get("component")
    result = dict(old, component=suites.PORTABLE_CASES)
    if original and original != suites.PORTABLE_CASES:
        result["oracle"] = original
    runner = (original or {}).get("runner")
    typed = {"testing::run_float_to_double_case": (-1, "float64"),
             "testing::run_embedding_case": (0, "int32"),
             "testing::run_nvidia_indexed_case": (1, "int64"),
             "testing::run_nvidia_index_reduction_case": (-1, "int64")}
    for case in result.get("cases", []):
        for tensor in spec["tensors"]:
            value = case[tensor["name"]]
            for item in value if tensor.get("list") else [value]:
                if item is None:
                    continue
                if tensor.get("placement") == "host":
                    item.setdefault("placement", "host")
                if tensor["access"] == "readwrite":
                    item.setdefault("expected", item["values"])
        if runner in typed:
            index, dtype = typed[runner]
            case[spec["tensors"][index]["name"]].setdefault("dtype", dtype)
    return result


def check_suite(old, new, path, *, migrated=False, case_names=None, session_migrations=()):
    def metadata(suite):
        return {k: v for k, v in suite.items() if k not in ("cases", "session_cases", "shared_cases")}

    expected = metadata(old)
    # A session projection may supplement a dedicated oracle, never replace it.
    if "external_driver" in old and "component" not in old and new.get("component") == suites.PORTABLE_CASES:
        expected["component"] = suites.PORTABLE_CASES
    if not migrated and expected != metadata(new):
        raise ValueError(f"released suite binding changed: {path}")
    for field in ("cases", "session_cases", "shared_cases"):
        targets = list(new.get(field, []))
        if migrated and field != "shared_cases":
            targets.extend(new.get("session_cases" if field == "cases" else "cases", []))
        if not migrated and field == "cases":
            targets.extend(case for case in new.get("session_cases", [])
                           if case["name"] in session_migrations)
        now = {case["name"]: contracts.serialized(case) for case in targets}
        for case in old.get(field, []):
            if migrated and case_names and case["name"] in case_names:
                case = dict(case, name=case_names[case["name"]])
            if now.get(case["name"]) != contracts.serialized(case):
                raise ValueError(f"released case changed or missing: {path}/{case['name']}")


def surface_digest(declarations):
    """Hash expanded public declarations, including inferred names and defaults."""
    return hashlib.sha256(contracts.serialized(declarations).encode()).hexdigest()


def project_fields(data, fields):
    values = {fields.get(name, name): value for name, value in data.items()}
    if len(values) != len(data):
        raise ValueError("operator migration collides with an existing field")
    return values


def migrate_fixture(suite, migration):
    """Translate audited names for comparison only. Preserve every archived value."""
    for section in ("cases", "session_cases", "shared_cases"):
        for i, case in enumerate(suite.get(section, [])):
            row = project_fields(case, migration.get("tensors", {}))
            if "attributes" in row or migration.get("constants"):
                attrs = project_fields(row.get("attributes", {}), migration.get("attributes", {}))
                for key, value in migration.get("constants", {}).items():
                    if key in attrs:
                        raise ValueError("fixed migration attribute conflicts with archived value")
                    attrs[key] = value
                row["attributes"] = attrs
            suite[section][i] = row


def check_dtype_correction(path, old, new, change):
    """Only remove pinned, unreachable storage types from the existing declaration."""
    removed = change["removed_dtypes"]
    if (not isinstance(removed, list) or not removed or
            not all(isinstance(dtype, str) and dtype in contracts.RULE_DTYPES for dtype in removed) or
            len(set(removed)) != len(removed)):
        raise ValueError(f"invalid dtype removals: {path}")
    # Dtype-only migrations preserve the contract key. A later baseline can
    # already contain the pinned target, which must now match exactly.
    digest = surface_digest(old)
    if digest == change.get("after"):
        before = change.get("before")
        if (not isinstance(before, list) or len(before) != 1 or
                not isinstance(before[0], str) or not re.fullmatch("[0-9a-f]{64}", before[0]) or
                digest in before or not set(removed).isdisjoint(old["dtypes"])):
            raise ValueError(f"invalid dtype-only correction: {path}")
        expected = old
    else:
        before = [digest]
        if not set(removed).issubset(old["dtypes"]):
            raise ValueError(f"invalid dtype removals: {path}")
        expected = dict(old, dtypes=[dtype for dtype in old["dtypes"] if dtype not in removed])
    record = {"path": path.as_posix(), "target": path.as_posix(),
              "before": before, "after": surface_digest(expected),
              "removed_dtypes": removed}
    if not expected["dtypes"] or change != record or contracts.serialized(new) != contracts.serialized(expected):
        raise ValueError(f"invalid dtype-only correction: {path}")


def compare_release(revision, *, stable_digest=None, migrations=None):
    """Check archived inputs. Public replacements require a separately pinned manifest."""
    migrations = migrations or {}
    bindings = {}
    stable = stable_digest is not None
    # Read data only. Never execute a previous revision's generators or build files.
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("expected a full release commit")
    data = subprocess.check_output(["git", "archive", revision, "contracts", "suites",
                                    "legacy/lm/mappings", "legacy/lm/additions", "legacy/lm/extensions",
                                    "legacy/lm/legacy-dispatch.json"], cwd=ROOT)
    if not stable:
        adapter = importlib.util.spec_from_file_location(
            "_compat", ROOT / "legacy/tools/generate_compat.py")
        compat = importlib.util.module_from_spec(adapter)
        adapter.loader.exec_module(compat)
    # A binding rename can move a declaration and its suite together. Resolve
    # by identity, never infer a successor from a filename or a higher version.
    paths = sorted((ROOT / "contracts").rglob("*.json"))
    current = {contracts.contract_key(contracts.read_contract(p)): p for p in paths}
    if len(current) != len(paths):
        raise ValueError("duplicate contract identity")
    # Only audited, exact before/after pairs may consolidate contracts. The
    # table is not used by the SDK, registration, or runtime dispatch.
    transitions = {}
    projections = {}
    changes = [] if stable else contracts.read_json(ROOT / "profiles/base/contract-transitions.json")
    for change in changes:
        if "projection" in change:
            pair = change["projection"]
            projections[pair["before"]] = pair["after"]
        for digest in change["predecessors"]:
            if digest in transitions:
                raise ValueError("ambiguous contract transition")
            transitions[digest] = change

    def fingerprint(spec):
        return hashlib.sha256(contracts.canonical_contract(spec).encode()).hexdigest()

    released = {}
    moved = {}
    checked = set()
    with tarfile.open(fileobj=io.BytesIO(data)) as files:
        for entry in sorted(files, key=lambda item: item.name):
            if not entry.isfile() or not entry.name.endswith(".json"):
                continue
            path = Path(entry.name)
            old = json.loads(files.extractfile(entry).read())
            target = ROOT / path
            transition = None
            migration = None
            if path.parts[0] == "contracts":
                old = contracts.expand_rule(old)
                released[entry.name] = old
                name = contracts.contract_key(old)
                if name in migrations:
                    migration = migrations[name]
                    if "removed_dtypes" in migration:
                        if current.get(name) != target:
                            raise ValueError(f"dtype correction cannot change identity or path: {path}")
                        check_dtype_correction(path, old, contracts.read_contract(target), migration)
                        # Keep strict suite and Legacy comparisons. No field or ID projection.
                        relative = path.relative_to("contracts")
                        moved[relative] = relative, None, None
                        checked.add(path)
                        continue
                    target = ROOT / migration["target"]
                    if (entry.name != migration["path"] or
                            surface_digest(old) not in migration["before"] or
                            target not in paths or name in current):
                        raise ValueError(f"invalid source migration: {path}")
                    replacement = contracts.read_contract(target)
                    if surface_digest(replacement) != migration["after"]:
                        raise ValueError(f"changed operator migration target: {target}")
                    bindings[old["id"]] = (replacement["id"], migration)
                    moved[path.relative_to("contracts")] = (
                        target.relative_to(ROOT / "contracts"), None, migration)
                    checked.add(path)
                    continue
                transition = transitions.get(fingerprint(old))
                key = transition["target"] if transition else contracts.contract_key(old)
                if key not in current:
                    raise ValueError(f"missing released contract: {key}")
                target = current[key]
                moved[path.relative_to("contracts")] = target.relative_to(ROOT / "contracts"), transition, None
            elif path.parts[0] == "suites":
                destination, transition, migration = moved[path.relative_to("suites")]
                target = ROOT / "suites" / destination
            elif path.parts[:3] in (("legacy", "lm", "additions"), ("legacy", "lm", "mappings")):
                binding = old.get("contract")
                name = binding.get("id") if isinstance(binding, dict) else binding
                if name in bindings:
                    replacement, change = bindings[name]
                    if isinstance(binding, dict):
                        binding["id"] = replacement
                    else:
                        old["contract"] = replacement
                        for key, field in (("arguments", "tensors"), ("attributes", "attributes")):
                            old[key] = project_fields(old[key], change.get(field, {}))
                        old["attributes"].update(change.get("constants", {}))
            new = contracts.read_json(target)
            if path == Path("legacy/lm/legacy-dispatch.json"):
                if any(k not in new or new[k] != v for k, v in old.items()):
                    raise ValueError("released legacy dispatch changed")
            elif path.parts[0] == "contracts" and transition:
                if fingerprint(contracts.expand_rule(new)) != transition["sha256"]:
                    raise ValueError(f"unapproved contract transition: {path}")
            elif path.parts[0] != "suites":
                if path.parts[0] == "contracts":
                    new = contracts.expand_rule(new)
                    if not stable:
                        old, new = contracts.wire_contract(old), contracts.wire_contract(new)
                    elif path != target.relative_to(ROOT):
                        raise ValueError(f"released public contract path changed: {path}")
                elif not stable and path.parts[:3] == ("legacy", "lm", "mappings"):
                    old, new = compat.wire_mapping(old), compat.wire_mapping(new)
                    before = hashlib.sha256(contracts.serialized(old).encode()).hexdigest()
                    if before in projections:
                        if hashlib.sha256(contracts.serialized(new).encode()).hexdigest() != projections[before]:
                            raise ValueError(f"unapproved compatibility projection: {path}")
                        checked.add(path)
                        continue
                if contracts.serialized(old) != contracts.serialized(new):
                    raise ValueError(f"released contract changed: {path}, add a version instead")
            else:
                spec = released[(Path("contracts") / path.relative_to("suites")).as_posix()]
                if "generator" in new:
                    if old.get("generator") != new["generator"] and "generator" in old:
                        raise ValueError(f"released fixture generator changed: {path}")
                    new = suites.read_suite(target)
                original = dict(new, contract=contracts.contract_key(spec)) if migration else new
                old = released_suite(old, original, spec, path)
                if migration:
                    migrate_fixture(old, migration)
                    old["contract"] = new["contract"]
                check_suite(old, new, path,
                            migrated=transition is not None and old["contract"] != new["contract"],
                            case_names=transition.get("case_names") if transition else None,
                            session_migrations=transition.get("session_migrations", ()) if transition else ())
            checked.add(path)
    pairs = {folder: {p.parts[1:] for p in checked if p.parts[0] == folder}
             for folder in ("contracts", "suites")}
    if not pairs["contracts"] or pairs["contracts"] != pairs["suites"]:
        raise ValueError("incomplete release catalog")
    # Both sides use today's expander. Anchor only the archived input set so
    # generator drift is visible without pinning future additions to the catalog.
    if stable and surface_digest(released) != stable_digest:
        raise ValueError(f"stable declaration expansion changed at {revision}")
    return len(checked)


# This is an inventory of source registrations across build options. It is
# deliberately narrower than C++: unresolved registrars are errors. Neither
# REQUIRES_CONTRACTS nor a reference in a plan is proof of registration.
_DEVICES = {device_catalog.cpp_enum(d): d for d in device_catalog.device_names()}
_UNITS = {".cc", ".cpp", ".cxx", ".cu", ".hip", ".mlu"}


def _active(file):
    # Inventory all build options but exclude branches known to be inactive.
    raw = file.read_text(encoding="utf-8-sig").replace("\\\n", "")
    text = assemble_providers._SKIP.sub(lambda m: " " + "\n" * m[0].count("\n"), raw)
    active, stack = True, []
    for line, original in zip(text.split("\n"), raw.split("\n")):
        directive = re.match(r"\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)", line)
        if not directive:
            if active:
                yield line, original
            continue
        kind, test = directive.groups()
        if kind == "endif":
            active, _ = stack.pop()
        else:
            parent, remaining = stack.pop() if kind in ("else", "elif") else (active, active)
            active = remaining and test.strip() != "0"
            stack.append((parent, remaining and test.strip() != "1"))


def _sources(file, texts):
    if file in texts:
        return
    lines = list(_active(file))
    texts[file] = "\n".join(line for line, _ in lines)
    for line, raw in lines:
        if not line.lstrip().startswith("#"):
            continue
        include = re.match(r'\s*#\s*include\s*"([^"\n]+)"', raw)
        if not include:
            continue
        name = include[1]
        header = (file.parent / name).resolve()
        if ROOT / "providers" in header.parents and header.is_file():
            _sources(header, texts)


def _body(text, start, pair="{}"):
    depth = 1
    for brace in re.finditer("[" + pair + "]", text[start:]):
        depth += 1 if brace[0] == pair[0] else -1
        if not depth:
            return text[start:start + brace.start()]
    raise ValueError("unclosed registration function")


def _device(text, fallback):
    explicit = set(re.findall(r"\bDevice::Type::(k\w+)\b", text))
    if len(explicit) > 1:
        raise ValueError("ambiguous registration device")
    return _DEVICES[explicit.pop()] if explicit else fallback


def _add_calls(body, var, target):
    pattern = r"\b" + var + r"\s*\.\s*add(?:_\w+)?\s*<\s*([\w:]+)\s*>\s*\("
    for call in re.finditer(pattern, body):
        args = _body(body, call.end(), "()")
        # Device checks inside the supports/prepare lambdas are not bindings.
        args = args.strip()
        if args.startswith("{"):
            args = args[1:-1]
        while "{" in args:
            start = args.index("{")
            end = start + len(_body(args, start + 1)) + 2
            args = args[:start] + " " + args[end:]
        yield call[1], _device(args, target)


def _registered(file, registration, cpp, mapped, device, forwarded=None):
    texts = {}
    _sources(file, texts)
    source = texts[file]
    anchor, group = registration
    callback = forwarded or anchor + "::publish"
    # An internal descriptor can inherit the args of a public contract.
    private = set(re.findall(r'\bstruct\s+(\w+)\s*:[^{}]*\{[^{}]*\bkey\s*=\s*"infini\.internal\.',
                             file.read_text(encoding="utf8")))
    aliases = defaultdict(set)
    for text in texts.values():
        # In a typed provider group bind<Impl> takes its contract from the
        # implementation base. Require the actual registration to use it.
        if group:
            for alias, key in re.findall(
                    r"\bstruct\s+(\w+)\s*:\s*[\w:]+\s*<\s*contracts::(\w+)\s*>", text):
                aliases[alias].add(cpp[key])
        for alias, key in re.findall(r"\busing\s+(\w+)\s*=\s*(?:[\w:]+::)?contracts::(\w+)\s*;", text):
            aliases[alias].add(cpp[key])
        for key in re.findall(r"\busing\s+[\w:]*contracts::(\w+)\s*;", text):
            aliases[key].add(cpp[key])
        if re.search(r"\busing\s+namespace\s+[\w:]*contracts\s*;", text):
            for key in cpp:
                aliases[key].add(cpp[key])
        for alias, key in re.findall(r"\bstruct\s+(\w+)\s*:\s*[\w:]*::(\w+CanonicalMapping)\b", text):
            aliases[alias].add(mapped[key])
    for alias, key in re.findall(r"\busing\s+(\w+)\s*=\s*\w+::(\w+)\s*;", source):
        if key in aliases:
            aliases[alias].update(aliases[key])

    def resolve(arg):
        key = arg.split("::")[-1]
        if "contracts::" in arg:
            return cpp[key]
        if key in mapped:
            return mapped[key]
        if key in aliases:
            if len(aliases[key]) != 1:
                raise ValueError(f"ambiguous contract alias {key}: {file}")
            return next(iter(aliases[key]))

    if not group:
        factory = re.search(r"\bProvider\s*<\s*([\w:]+)\s*>\s+" + callback + r"\s*\(", source)
        if not factory or not resolve(factory[1]):
            raise ValueError(f"unresolved provider factory: {file}")
        return {(_device(source[factory.end():], device), resolve(factory[1]))}

    def definitions(name, typed=False):
        scope, _, function = name.rpartition("::")
        if function == "publish":
            function = name
        signature = re.compile(r"\bvoid\s+" + function +
                               r"\s*\(\s*[\w:]*Registry\s*&\s*(\w+)[^;{}]*\)\s*\{")
        bodies = [(text, fn) for text in texts.values() for fn in signature.finditer(text)]
        if len(bodies) > 1 and scope:
            bodies = [(t, fn) for t, fn in bodies if scope in t]
        if len(bodies) > 1 and not typed:
            # Distinguish single-backend installers from per-contract overloads.
            bodies = [(t, fn) for t, fn in bodies if
                      re.search(r"template\s*<[^,<>]+>\s*$", t[:fn.start()])]
        return bodies, signature

    def visit(name, target, chain):
        if name in chain:
            raise ValueError(f"recursive registration: {file} ({name})")
        bodies, signature = definitions(name)
        if not bodies and not forwarded:
            # A sibling unit may own a forwarded registrar behind a build flag.
            siblings = []
            for sibling in file.parent.iterdir():
                if sibling != file and sibling.suffix in _UNITS:
                    text = assemble_providers._SKIP.sub(" ", sibling.read_text(encoding="utf-8-sig"))
                    if signature.search(text):
                        siblings.append(sibling)
            if len(siblings) == 1:
                return _registered(siblings[0], registration, cpp, mapped, target, name)
        if len(bodies) != 1:
            raise ValueError(f"unresolved or ambiguous registrar {name}: {file}")
        text, fn = bodies[0]
        body = _body(text, fn.end())
        var = fn[1]
        names = set()
        for arg, route in _add_calls(body, var, target):
            if arg not in private:
                names.add((route, resolve(arg)))
        for arg, value in re.findall(r"\bProvider\s*<\s*([\w:]+)\s*>\s*(\w+)\s*;", body):
            if re.search(r"\b" + var + r"\.add\s*\(\s*std::move\(" + value + r"\)", body):
                assignments = re.findall(r"\b" + value + r"\.device\s*=\s*([^;]+);", body)
                names.add((_device(" ".join(assignments), target), resolve(arg)))
        calls = r"\b([\w:]+)\s*(?:<([\w:,\s<>]+)>)?\s*\(\s*" + var + r"\s*[,)]"
        for helper, args in re.findall(calls, body):
            if helper == "compat::add_overload":
                continue  # Legacy slot, distinct from its public canonical view.
            args = [v.strip() for v in re.split(r",(?![^<>]*>)", args)]
            types = {resolve(arg) for arg in args} - {None}
            if args[0] in ("true", "false"):
                select, = re.findall(r"std::conditional_t\s*<\w+,\s*contracts::(\w+),\s*contracts::(\w+)>", text)
                types = {cpp[select[args[0] == "false"]]}
            elif helper.endswith("::register_direct"):
                types = {resolve("Contract")}
            route = _device(",".join(args), target)
            if len(types) > 1:
                raise ValueError(f"ambiguous template arguments for {helper}: {file}")
            if types and helper != "compat::add_canonical_native_view":
                candidates, _ = definitions(helper, typed=True)
                # Match the type actually passed to Registry::add, including
                # template parameters which may shadow aliases in the caller.
                bound = set()
                for t, m in candidates:
                    template = re.search(r"template\s*<([^<>]+)>\s*$", t[:m.start()])
                    if not template:
                        continue
                    formals = [p.split()[-1] for p in template[1].split(",")]
                    if len(formals) < len(args):
                        continue
                    params = dict(zip(formals, args))
                    impl = _body(t, m.end())
                    if "::add_canonical_native_view<" in impl:
                        bound.add(route)
                    for alias, owner in re.findall(
                            r"\busing\s+(\w+)\s*=\s*typename\s+(\w+)::Contract\s*;", impl):
                        if owner in params and resolve(params[owner]):
                            params[alias] = params[owner]
                    for arg, actual in _add_calls(impl, m[1], route):
                        if args[0] not in ("true", "false") and resolve(params.get(arg, arg)) not in types:
                            raise ValueError(f"conflicting typed registrar {helper}: {file}")
                        bound.add(actual)
                if len(bound) != 1:
                    raise ValueError(f"unresolved typed registrar {helper}: {file}")
                route = bound.pop()
            if types:
                names.update((route, key) for key in types)
            else:
                names.update(visit(helper, route, chain + [name]))
        if not names or any(key is None for _, key in names):
            raise ValueError(f"unresolved registered contract: {file} ({name})")
        return names

    return visit(callback, device, [])


def _inventory(catalog):
    cpp = {spec["cpp_name"]: k for k, spec in catalog.items()}
    keys = {contracts.contract_key(spec): k for k, spec in catalog.items()}
    mapped = {}
    for path in (ROOT / "legacy/lm/mappings").glob("*.json"):
        entry = contracts.read_json(path)
        if "contract" in entry:
            # Same overload-specific mapping name as generate_compat.py.
            key = keys[contracts.contract_key(entry["contract"])]
            cls, canonical = entry["public_class"], catalog[key]["cpp_name"]
            symbol = (cls if cls == canonical else cls + "To" + canonical) + "CanonicalMapping"
            if symbol in mapped:
                raise ValueError(f"duplicate canonical mapping {symbol}: {path}")
            mapped[symbol] = key
        elif not entry.get("declaration_only"):
            raise ValueError(f"legacy mapping has no contract: {path}")
    for path in (ROOT / "legacy/lm/additions").glob("*.json"):
        entry = contracts.read_json(path)
        if not entry.get("declaration_only") and not any(
                spec["id"] == entry.get("contract") for spec in catalog.values()):
            raise ValueError(f"legacy addition has no matching contract: {path}")
    providers = ROOT / "providers"
    packages = {p.parent: p for p in providers.rglob("provider-package.cmake")}
    for file in sorted(providers.rglob("*")):
        if file.suffix not in _UNITS:
            continue
        if file.parent == providers / "portable" / "ops":
            entry = assemble_providers._anchor(file)
            names = re.findall(r'\binstall<infini::ops::contracts::(\w+),\s*Logic>', file.read_text())
            if entry != ("portable_" + file.stem, "_SET") or len(names) != 1 or names[0] not in cpp:
                raise ValueError(f"invalid portable implementation: {file}")
            key = cpp[names[0]]
            if catalog[key]["functional_name"] != file.stem:
                raise ValueError(f"portable implementation does not match contract: {file}")
            yield file.relative_to(ROOT).as_posix(), file.stem, "tree", "portable/ops", [("portable", key)]
            continue
        entry = assemble_providers._anchor(file)
        if entry is None:
            continue
        registration = entry[0], entry[1] == "_SET"
        package = next((p for p in file.parents if p in packages), file.parent)
        device = file.relative_to(providers).parts[0]
        # Shared packages select a device at build time. Keep their routes
        # distinct from evidence of a registration on a specific device.
        if device not in ("runtime", "common"):
            device = device_catalog.canonical_name(device)
        anchor = registration[0]
        if package.name == "ops" and file.parent.parent.parent == package:
            leaf = file.parent.relative_to(package).as_posix()
            text = assemble_providers._SKIP.sub(" ", file.read_text(encoding="utf-8-sig"))
            names = {cpp[n] for n in re.findall(r"\bcontracts::(\w+)", text) if n in cpp}
            if leaf not in catalog or (names and leaf not in names):
                raise ValueError(f"implementation path does not match contract: {file}")
            basis = "tree"
            if anchor is not None:
                raise ValueError(f"expected automatic implementation class: {file}")
            routes = {(device, leaf)}
        else:
            if not anchor:
                raise ValueError(f"automatic provider outside implementation tree: {file}")
            basis = "registration"
            try:
                routes = _registered(file, registration, cpp, mapped, device)
            except (KeyError, ValueError) as e:
                raise ValueError(f"cannot resolve registrations in {file}: {e}") from e
        yield (file.relative_to(ROOT).as_posix(), anchor or "automatic", basis,
               package.relative_to(providers).as_posix(), sorted(routes))


def registrations(catalog, routes=None):
    # Declared mappings are source inventory, not proof of device qualification.
    for adapter in sorted((ROOT / "providers").rglob("provider_adapter.py")):
        package = adapter.parent
        entry = package / "provider-package.cmake"
        if not entry.is_file() or "infiniops_generate_providers(" not in entry.read_text():
            raise ValueError(f"unwired provider adapter: {adapter}")
        _, keys = generate_providers.load_adapter(adapter)
        if keys - catalog.keys():
            raise ValueError(f"unknown generated contracts: {sorted(keys - catalog.keys())}")
        source = adapter.relative_to(ROOT).as_posix()
        if routes is not None:
            routes.extend((source, "catalog", package.relative_to(ROOT / "providers").as_posix(),
                           "generated", key) for key in sorted(keys))
        yield source, "catalog", "generated", sorted(keys)
    for source, anchor, basis, package, entries in _inventory(catalog):
        if routes is not None:
            routes.extend((source, anchor, package, device, key) for device, key in entries)
        yield source, anchor, basis, sorted({key for _, key in entries})


# A new semantic family is a catalog design decision. Individual operators
# and backend packages are discovered from source, never enumerated here.
PUBLIC_FAMILIES = frozenset({
    "activation", "arithmetic", "attention", "conversion", "creation",
    "indexing", "linear_algebra", "loss", "moe", "movement", "normalization",
    "optimizer", "position", "quantization", "reduction", "sampling",
    "sequence", "spatial",
})


def check_family_layout(names):
    """Validate public paths without coupling the runtime to source layout."""
    owners = {}
    for name in names:
        parts = name.split("/")
        if len(parts) != 2 or parts[0] not in PUBLIC_FAMILIES:
            raise ValueError(f"expected <semantic family>/<operator>, see docs/OPERATOR-FAMILIES.md: {name}")
        family, op = parts
        if op in owners:
            raise ValueError(f"multiple public families for {op}: {owners[op]}, {family}")
        owners[op] = family

    for op, family in owners.items():
        if op.endswith("_backward"):
            forward = op[:-len("_backward")]
            if forward in owners and owners[forward] != family:
                raise ValueError(f"keep {op} with {forward} in {owners[forward]}")


def _fixture_input(tensor, access):
    """Canonicalize storage spelling, keeping execution-relevant layout and inputs."""
    if tensor is None:
        return None
    if isinstance(tensor, list):
        return [_fixture_input(item, access) for item in tensor]
    shape = tensor["shape"]
    strides = tensor.get("strides") or suites.contiguous_strides(shape)
    dtype = tensor.get("dtype", "float32")
    # Output shape and placement affect a call, but write-only poison does not.
    values = None if access == "write" else suites.expand_tensor_values(
        tensor["values"], double_precision=dtype == "float64")
    return shape, strides, dtype, tensor.get("placement", "device"), values


def check_authored_coverage(name, spec, suite):
    """Require distinct inputs and a mandatory contract rejection before deriving probes."""
    mandatory = suite["cases"] + suite.get("shared_cases", [])
    if not any(case.get("expect_reject") == "contract" for case in mandatory):
        raise ValueError(f"missing mandatory contract rejection: {name}")
    defaults = {attr["name"]: attr["default"] for attr in spec["attributes"] if "default" in attr}
    positives = set()
    for case in mandatory + suite.get("session_cases", []):
        if "expect_reject" in case:
            continue
        attrs = {**defaults, **case["attributes"]}
        tensors = [_fixture_input(case[t["name"]], t["access"]) for t in spec["tensors"]]
        positives.add(contracts.serialized([attrs, tensors]))
        if len(positives) >= 2:
            return
    raise ValueError(f"need two distinct authored positive inputs: {name}")


def check_dtype_fixtures(name, spec, suite):
    """Require a fixture or probe for each storage type, excluding rejection tests.

    Presence here does not certify a dtype combination on hardware. The
    device runner independently reports actual qualification of each probe.
    """
    cases = suite["cases"] + suite.get("session_cases", [])
    shared = suite.get("shared_cases", [])
    derived = dtype_variants.additional_cases(spec, cases, shared_cases=shared)
    observed = dtype_variants.fixture_dtypes(spec, cases + shared + derived)
    missing = sorted(set(spec["dtypes"]) - observed)
    if missing:
        raise ValueError(f"missing positive fixture or dtype probe for {name}: {missing}")


def check(output=None):
    paths = sorted((ROOT / "contracts").rglob("*.json"))
    catalog = {p.relative_to(ROOT / "contracts").with_suffix("").as_posix(): spec
               for p, spec in zip(paths, contracts.load_catalog(paths))}
    check_family_layout(catalog)
    for path, (name, spec) in zip(paths, catalog.items()):
        declaration = contracts.read_json(path)
        if not ("signature" in declaration or "elementwise" in declaration):
            raise ValueError(f"public contracts require signature or elementwise: {name}")
        if path.stem != spec["functional_name"] or re.search(r"_v[0-9]+$", path.stem):
            raise ValueError(f"use the canonical functional name for the contract and suite: {name}")
    pairs = [ROOT / "suites" / (name + ".json") for name in catalog]
    if not catalog or set(pairs) != set((ROOT / "suites").rglob("*.json")):
        raise ValueError("expected one same-path suite per public contract")
    rows = []
    normalized = {}
    for (name, spec), path in zip(catalog.items(), pairs):
        suite = suites.read_suite(path)
        key = contracts.contract_key(spec)
        if suite["contract"] != key or not any("expect_reject" not in case for case in suite["cases"]):
            raise ValueError(f"wrong suite binding or missing positive case: {name}")
        rule = spec["rule"]
        if isinstance(rule, dict) and not (ROOT / "include" / rule["header"]).is_file():
            raise ValueError(f"missing public rule: {name}")
        generate_tuning_codec.generate(spec)
        if suite.get("component") != suites.PORTABLE_CASES:
            raise ValueError(f"public suites must directly declare tensor_cases: {name}")
        check_authored_coverage(name, spec, suite)
        check_dtype_fixtures(name, spec, suite)
        normalized[name] = {k: v for k, v in suite.items() if k not in ("oracle", "external_driver")}
        rows.append((key, name, ",".join(spec["dtypes"]), len(suite["cases"]) + len(suite.get("session_cases", [])) + len(suite.get("shared_cases", [])),
                     suite["component"]["format"]))
    with tempfile.TemporaryDirectory() as work:
        suites.generate(paths, pairs, None, runner_output_dir=Path(work))
        # Revalidate the normalized data as a standalone suite. No external
        # driver or CPU-only oracle may be needed to interpret a released case.
        projections = []
        for name, data in normalized.items():
            projection = Path(work) / "normalized" / (name + ".json")
            projection.parent.mkdir(parents=True, exist_ok=True)
            projection.write_text(json.dumps(data, allow_nan=False))
            projections.append(projection)
        suites.generate(paths, projections, None, runner_output_dir=Path(work) / "canonical")
    routes = []
    sources = list(registrations(catalog, routes))
    missing = set(catalog) - {name for _, _, _, names in sources for name in names}
    if missing:
        raise ValueError(f"contracts without a registration source: {sorted(missing)}")
    if output:
        output.mkdir(exist_ok=True, parents=True)
        for name, data in normalized.items():
            path = output / "tensor_cases" / (name + ".json")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        with (output / "operators.tsv").open("w", newline="", encoding="utf8") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(("key", "path", "dtype_domain", "cases", "fixture", "registration_sources"))
            for row in rows:
                writer.writerow((*row, ";".join(p for p, _, _, names in sources if row[1] in names)))
        with (output / "registrations.tsv").open("w", newline="", encoding="utf8") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(("source", "anchor", "basis", "contract_references"))
            writer.writerows((p, a, b, ";".join(names)) for p, a, b, names in sources)
        with (output / "registration_routes.tsv").open("w", newline="", encoding="utf8") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(("source", "anchor", "package", "device", "contract"))
            writer.writerows(routes)
    print(f"contracts={len(rows)} suites={len(pairs)} cases={sum(r[3] for r in rows)} "
          f"registration_sources={len(sources)} routes={len(routes)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", help="historical release with audited transitions")
    parser.add_argument("--stable-baseline", nargs=2, action="append", metavar=("COMMIT", "SURFACE_SHA256"),
                        help="stable release and digest of its expanded declarations")
    parser.add_argument("--migrations-sha256", help="pin audited public replacements for release checks")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    migrations = {}
    if args.migrations_sha256:
        manifest = ROOT / "profiles/base/operator-migrations.json"
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != args.migrations_sha256:
            raise ValueError("unexpected operator migration manifest")
        migrations = contracts.read_json(manifest)
    if args.baseline:
        print(f"protected_files={compare_release(args.baseline, migrations=migrations)}")
    for commit, digest in args.stable_baseline or ():
        print(f"stable_protected_files={compare_release(commit, stable_digest=digest, migrations=migrations)}")
    check(args.output)
