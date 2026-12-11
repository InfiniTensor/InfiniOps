#!/usr/bin/env python3
"""Emit the frozen by-value dispatch ABI for selected legacy consumers."""

import argparse
import json
from pathlib import Path

from generate_compat import unique_object, write_changed


def generate(catalog, profile, header, source):
    declarations, definitions = [], []
    for cls, signatures in sorted(profile.items()):
        if not isinstance(signatures, list) or not signatures:
            raise ValueError(f"expected compatibility signatures for {cls}")
        if isinstance(signatures[0], str):
            signatures = [signatures]
        seen = set()
        # These are the historical exported parameter types, distinct from
        # the reference-taking C++ Binding overloads behind them.
        for types in signatures:
            if not isinstance(types, list) or not all(isinstance(arg, str) for arg in types):
                raise ValueError(f"invalid compatibility signature for {cls}: {types}")
            if tuple(types) in seen:
                raise ValueError(f"duplicate compatibility signature for {cls}: {types}")
            seen.add(tuple(types))
            matches = [
                entry["arguments"] for entry in catalog
                if entry["class_name"] == cls
                and [arg["type"] for arg in entry["arguments"]] == types
            ]
            if len(matches) != 1:
                raise ValueError(f"expected one compatibility overload for {cls}{types}")
            params = "".join(f", {arg['type']} {arg['name']}" for arg in matches[0])
            args = "".join(f", {arg['name']}" for arg in matches[0])
            call = f"void Call{cls}(const Handle& handle, const Config& config{params})"
            declarations.append(f"INFINIOPS_API {call};")
            definitions.append(f"{call} {{ compat::Binding<{cls}>::call(handle, config{args}); }}")
        indices = f"std::vector<std::size_t> ActiveImplementationIndicesFor{cls}(Device::Type device)"
        declarations.append(f"INFINIOPS_API {indices};")
        definitions.append(f"{indices} {{ return compat::Binding<{cls}>::indices(device); }}")

    namespace = "namespace infini::ops::generated_dispatch {\n"
    write_changed(header, "#pragma once\n#include <infini/ops/compat/operator.h>\n"
                  + namespace + "\n".join(declarations) + "\n}\n")
    write_changed(source, "#include <infini/ops/compat/generated.h>\n"
                  "#include <infini/ops/compat/generated_dispatch.h>\n"
                  + namespace + "\n".join(definitions) + "\n}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("catalog", "header", "source"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--profile", required=True, action="append", type=Path)
    parser.add_argument("--operators", nargs="+")
    opts = parser.parse_args()
    catalog = json.loads(opts.catalog.read_text(encoding="utf-8"))
    profile = {}
    for path in opts.profile:
        entries = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
        duplicate = profile.keys() & entries.keys()
        if duplicate:
            parser.error(f"Legacy dispatch profiles overlap: {', '.join(sorted(duplicate))}")
        profile.update(entries)
    if opts.operators:
        selected = set(opts.operators)
        if len(selected) != len(opts.operators) or selected - profile.keys():
            parser.error("unknown or duplicate requested legacy dispatch operator")
        profile = {name: signatures for name, signatures in profile.items() if name in selected}
    generate(catalog, profile, opts.header, opts.source)
