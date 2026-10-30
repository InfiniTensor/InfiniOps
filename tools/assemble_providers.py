#!/usr/bin/env python3
"""Generate explicit source-provider references; no static constructors."""

import argparse
from pathlib import Path
import re


def assemble(sources, output, count_output=None):
    names = []
    for source in sources:
        found = re.findall(
            r"^\s*INFINIOPS_REGISTER_PROVIDER\(\s*([A-Za-z_][A-Za-z_0-9]*)\s*,",
            source.read_text(encoding="utf-8"),
            re.MULTILINE,
        )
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
    output.write_text(
        "#include <infini/ops/provider_sdk.h>\n"
        "namespace infini::ops::sdk {\n"
        + declarations
        + "\nINFINIOPS_INTERNAL void register_assembled_providers(Registry& registry) {\n"
        + calls
        + "\n}\n}\n",
        encoding="utf-8",
    )
    if count_output:
        count_output.write_text(str(len(names)), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count-output", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    args = parser.parse_args()
    assemble(args.sources, args.output, args.count_output)
