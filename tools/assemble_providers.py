#!/usr/bin/env python3
"""Generate explicit source-provider references; no static constructors."""

import argparse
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
_MARKER = re.compile(r'\bINFINIOPS_REGISTER_PROVIDER(_SET)?\b')
_NAME = re.compile(r'\s*\(\s*([A-Za-z_][A-Za-z_0-9]*)\s*,')


def registration(source):
    text = re.sub(r"\\\n", "", source.read_text(encoding="utf-8-sig"))
    if "INFINIOPS_REGISTER_PROVIDER" not in text:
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
                name = _NAME.match(text, offset + marker.end())
                if not name:
                    raise ValueError(f"{source}:{number}: invalid provider registration anchor")
                if found:
                    raise ValueError(f"{source}: expected at most one provider registration anchor")
                found = name[1], bool(marker[1])
        offset += len(line)
    return found


def assemble(sources, output, count_output=None):
    names = []
    has_sets = False
    for source in sources:
        entry = registration(source)
        if entry is None:
            continue  # An ordinary helper translation unit needs no registration.
        name, is_set = entry
        if name in names:
            raise ValueError(f"duplicate provider registration anchor: {name}")
        names.append(name)
        has_sets |= is_set
    if not names:
        raise ValueError("source package contains no provider registration anchor")
    declarations = "\n".join(
        f"INFINIOPS_INTERNAL void register_{name}(Registry&);" for name in names
    )
    calls = "\n".join(f"  register_{name}(registry);" for name in names)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_changed(
        output,
        "#include <infini/ops/provider_sdk.h>\n"
        "namespace infini::ops::sdk {\n"
        + declarations
        + "\nINFINIOPS_INTERNAL void register_assembled_providers(Registry& registry) {\n"
        + calls
        + "\n}\n}\n",
    )
    if count_output:
        # Single factories add exactly one descriptor. A set's descriptor/view
        # count is runtime information; -1 means not statically countable.
        # Package consumers must check their expected runtime inventories.
        write_changed(count_output, str(-1 if has_sets else len(names)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(fromfile_prefix_chars="@")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count-output", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    args = parser.parse_args()
    assemble(args.sources, args.output, args.count_output)
