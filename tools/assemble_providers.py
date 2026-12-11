#!/usr/bin/env python3
"""Generate explicit source-provider references; no static constructors."""

import argparse
from pathlib import Path
import re


def write_changed(path, text):
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return
    path.write_text(text, encoding="utf-8")


def assemble(sources, output, count_output=None):
    names = []
    has_sets = False
    for source in sources:
        text = source.read_text(encoding="utf-8")
        found = re.findall(
            r"^\s*INFINIOPS_REGISTER_PROVIDER(?:_SET)?\(\s*([A-Za-z_][A-Za-z_0-9]*)\s*,",
            text,
            re.MULTILINE,
        )
        has_sets = has_sets or bool(re.search(
            r"^\s*INFINIOPS_REGISTER_PROVIDER_SET\(", text, re.MULTILINE
        ))
        if len(found) > 1:
            raise ValueError(
                f"{source}: expected at most one provider registration anchor"
            )
        if not found:
            continue  # An ordinary helper translation unit needs no registration.
        if found[0] in names:
            raise ValueError(f"duplicate provider registration anchor: {found[0]}")
        names.extend(found)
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
