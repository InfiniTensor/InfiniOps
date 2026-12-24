#!/usr/bin/env python3
"""Generate explicit source-provider references; no static constructors."""

import argparse
import json
from pathlib import Path
import re


def write_changed(path, text):
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return
    path.write_text(text, encoding="utf-8")


# Registration is a translation-unit declaration. Resolve literal branches,
# but never guess compiler definitions or vendor-preprocessor behavior.
_SKIP = re.compile(
    r'//[^\n]*|/\*.*?\*/|R"(?P<delim>[^ \t\n()\\]{0,16})\(.*?\)(?P=delim)"'
    r'|"(?:\\.|[^"\\\n])*"|(?<!\w)\'(?:\\.|[^\'\\\n])*\'', re.DOTALL)
_MARKER = re.compile(r'\bINFINIOPS_REGISTER_(?:PROVIDER(_SET|_PRIMARY|_VARIANT)?|IMPL(_PRIMARY|_VARIANT)|(PACKAGE))\b')
_NAME = re.compile(r'\s*\(\s*([A-Za-z_][A-Za-z_0-9]*)\s*,')


def _anchor(source):
    text = re.sub(r"\\\n", "", source.read_text(encoding="utf-8-sig"))
    if "INFINIOPS_REGISTER_" not in text:
        return None
    text = _SKIP.sub(lambda m: " " + "\n" * m.group().count("\n"),
                     text)
    active, stack, found = True, [], None
    lines = text.splitlines(keepends=True)
    offset = 0
    for number, line in enumerate(lines, 1):
        directive = re.match(r"\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)", line)
        if directive:
            kind, test = directive.groups()
            if kind in ("elif", "else", "endif") and not stack:
                raise ValueError(f"{source}:{number}: unmatched #{kind}")
            if kind == "endif":
                active, _ = stack.pop()
            else:
                if kind in ("elif", "else"):
                    parent, remaining = stack.pop()
                else:
                    parent, remaining = active, active
                if kind == "else" or test.strip() == "1":
                    active, remaining = remaining, False
                elif test.strip() == "0" or remaining is False:
                    active = False
                else:
                    active = remaining = None  # Unknown branches require a compiler.
                stack.append((parent, remaining))
        elif active is not False:
            for marker in _MARKER.finditer(line):
                if active is None or line.lstrip().startswith("#"):
                    raise ValueError(f"{source}:{number}: select conditional provider sources in CMake")
                if marker[3]:
                    if found or not re.match(r"\s*\(\s*(?:::)?[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*\s*\)",
                                             text[offset + marker.end():]):
                        raise ValueError(f"{source}:{number}: expected one package callback")
                    found = None, "_SET"
                    continue
                if marker[2]:
                    if found or not re.match(r"\s*\(\s*[A-Za-z_][A-Za-z_0-9]*\s*\)", text[offset + marker.end():]):
                        raise ValueError(f"{source}:{number}: expected one implementation class")
                    found = None, marker[2]
                    continue
                name = _NAME.match(text, offset + marker.end())
                if not name:
                    raise ValueError(f"{source}:{number}: invalid provider registration anchor")
                if found:
                    raise ValueError(f"{source}: expected at most one provider registration anchor")
                found = name[1], marker[1]
        offset += len(line)
    return found


def registration(source):
    entry = _anchor(source)
    return (entry[0], entry[1] == "_SET") if entry else None


def leaf_metadata(index, records):
    if not records:
        return {}
    from device_catalog import cpp_enum
    contracts = {c["path"]: c for c in json.loads(index.read_text(encoding="utf8"))["contracts"]}
    leaves = {}
    for path, contract, device in records:
        item = contracts[contract]
        source = Path(path)
        if source in leaves:
            raise ValueError(f"duplicate source provider: {source}")
        leaves[source] = item["key"], item["sha256"], cpp_enum(device)
    return leaves


def assemble(sources, output, count_output=None, leaves=None, package_anchors=None, leaf_anchors=None,
             package_sources=None):
    owners = {}
    for path, owner in package_sources or ():
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", owner):
            raise ValueError(f"invalid package anchor: {owner}")
        owners.setdefault(Path(path), set()).add(owner)
    anchors = {Path(path): name for path, name in leaf_anchors or ()}
    preserved = {Path(path): anchor for path, anchor in package_anchors or ()}
    pending = dict(leaves or {})
    implementations = []
    names = []
    aliases = {}
    has_sets = False
    for source in sources:
        entry = _anchor(source)
        expected = preserved.pop(source, None)
        if expected and (entry != (None, "_PRIMARY") or anchors.get(source) != f"leaf_{expected}"):
            raise ValueError(f"{source}: expected preserved package anchor {expected}")
        metadata = pending.pop(source, None)
        if bool(metadata) != bool(entry and entry[1] in ("_PRIMARY", "_VARIANT")):
            raise ValueError(f"{source}: expected a source provider with matching package metadata")
        if entry is None:
            continue  # An ordinary helper translation unit needs no registration.
        name, role = entry
        if name is None and role == "_SET":
            candidates = owners.get(source, ())
            if len(candidates) != 1:
                raise ValueError(f"{source}: automatic package registration requires one package owner")
            name, = candidates
        elif name is None:
            name = anchors.get(source)
            if not name or not re.fullmatch(r"leaf_[a-zA-Z0-9_]+", name) or not re.fullmatch(r"impl_[0-9]{4,}", source.stem):
                raise ValueError(f"{source}: automatic registration requires a numbered implementation tree source")
        if name in names or name in aliases or (expected and (expected in names or expected in aliases)):
            raise ValueError(f"duplicate provider registration anchor: {expected or name}")
        # Preserve the original one-argument entry and its position before
        # new primaries and variants. The implementation gets the same
        # contract and device checks as any other numbered source.
        if expected:
            aliases[name] = expected
        names.append(expected or name)
        has_sets |= role == "_SET"
        if metadata:
            implementations.append((role, name, metadata))
    if pending or preserved:
        raise ValueError("source provider absent from assembly")
    if not names:
        raise ValueError("source package contains no provider registration anchor")
    count = len(names)
    special = {name for _, name, _ in implementations}
    names = [name for name in names if name not in special]
    declarations = "\n".join(
        f"INFINIOPS_INTERNAL void register_{name}(Registry&);" for name in names
    )
    calls = "\n".join(f"  register_{name}(registry);" for name in names)
    if implementations:
        for _, name, (key, digest, device) in sorted(implementations):
            declarations += (f"\nINFINIOPS_INTERNAL void register_{name}(Registry&, "
                             "std::string_view, std::string_view, Device::Type);")
            invoke = (f"register_{name}(registry, {json.dumps(key)}, "
                      f"{json.dumps(digest)}, Device::Type::{device});")
            if name in aliases:
                declarations += (f"\nINFINIOPS_INTERNAL void register_{aliases[name]}(Registry& registry) {{"
                                 f"\n  {invoke}\n}}")
            else:
                calls += "\n  " + invoke
    output.parent.mkdir(parents=True, exist_ok=True)
    write_changed(
        output,
        ("#include <infini/ops/source_provider.h>\n" if implementations else
         "#include <infini/ops/provider_sdk.h>\n")
        + "namespace infini::ops::sdk {\n"
        + declarations
        + "\nINFINIOPS_INTERNAL void register_assembled_providers(Registry& registry) {\n"
        + calls
        + "\n}\n}\n",
    )
    if count_output:
        # Single factories add exactly one descriptor. A set's descriptor/view
        # count is runtime information; -1 means not statically countable.
        # Package consumers must check their expected runtime inventories.
        write_changed(count_output, str(-1 if has_sets else count))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(fromfile_prefix_chars="@")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count-output", type=Path)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--leaf-anchor", nargs=2, action="append")
    parser.add_argument("--package-source", nargs=2, action="append")
    parser.add_argument("--package-anchor", nargs=2, action="append")
    parser.add_argument("--implementation", nargs=3, action="append")
    parser.add_argument("sources", type=Path, nargs="+")
    args = parser.parse_args()
    assemble(args.sources, args.output, args.count_output, leaf_metadata(args.index, args.implementation),
             args.package_anchor, args.leaf_anchor, args.package_source)
