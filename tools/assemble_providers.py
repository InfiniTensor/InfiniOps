#!/usr/bin/env python3
"""Generate explicit source-provider references; no static constructors."""

import argparse
from pathlib import Path
import re


def assemble(sources, output):
    names = []
    for source in sources:
        found = re.findall(
            r"^\s*INFINIOPS_REGISTER_PROVIDER\(\s*([A-Za-z_][A-Za-z_0-9]*)\s*,",
            source.read_text(encoding="utf-8"),
            re.MULTILINE,
        )
        if len(found) != 1:
            raise ValueError(
                f"{source}: expected exactly one provider registration anchor"
            )
        if found[0] in names:
            raise ValueError(f"duplicate provider registration anchor: {found[0]}")
        names.extend(found)
    declarations = "\n".join(f"void register_{name}(Registry&);" for name in names)
    calls = "\n".join(f"  register_{name}(registry);" for name in names)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "#include <infini/ops/provider_sdk.h>\n"
        "namespace infini::ops::sdk {\n"
        + declarations
        + "\nvoid register_assembled_providers(Registry& registry) {\n"
        + calls
        + "\n}\n}\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("sources", type=Path, nargs="+")
    args = parser.parse_args()
    assemble(args.sources, args.output)
