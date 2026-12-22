"""Generate strict same-overload views using the validated compatibility catalog."""
import argparse
import json
from pathlib import Path
import re


def projection(spec, row):
    mapping = row["compatibility_mapping"]["projection"]
    if (mapping["execution"] != "native_overload" or spec.get("invocation")
            or row["dynamic_arguments"] or mapping.get("fixed_arguments")
            or mapping.get("metadata_arguments") or mapping.get("canonical_invocation")):
        raise ValueError("requires a semantic adapter")
    args = mapping["arguments"]
    positions = {a["name"]: i for i, a in enumerate(args)}
    used = set()

    def ref(name):
        if not isinstance(name, str) or name not in positions or name in used:
            raise ValueError("requires a direct argument mapping")
        used.add(name)
        return f"std::get<{positions[name]}>(args)"

    inputs = [ref(mapping["canonical_arguments"][t["name"]]) for t in spec["tensors"]]
    attributes = []
    for field in spec["attributes"]:
        value = mapping["canonical_attributes"][field["name"]]
        if set(value) != {"argument"}:
            raise ValueError("only explicit attributes can use direct projection")
        attributes.append(ref(value["argument"]))
    if used != set(positions):
        raise ValueError("incomplete projection")
    old = row["class_name"] + "Overload" + str(row["execution_family"]["overload_index"])
    new = spec["cpp_name"]
    if not all(re.fullmatch("[a-zA-Z_][a-zA-Z_0-9]*", s) for s in (old, new)):
        raise ValueError("invalid projection identifier")
    cls = row["class_name"]
    canonical = (cls if cls == new else cls + "To" + new) + "CanonicalMapping"
    return f"""template <class Concrete> struct ProjectedRoute<Concrete, {old}> {{
  static constexpr bool available = true;
  using View = contracts::{new};
  ProjectedPlan<View> route;
  static View::Args tensors(const {old}::Args &args) {{ return {{{", ".join(inputs)}}}; }}
  static View::Attrs attributes(const {old}::Args &args) {{ return {{{", ".join(attributes)}}}; }}
  void bind(const Context &ctx, const {old}::Args &args, Preparation purpose,
            bool graph, std::size_t slot) {{
    if (slot == {canonical}::default_implementation_index)
      route.bind(ctx, tensors(args), attributes(args), purpose, graph);
  }}
  void disable() noexcept {{ route.disable(); }}
  bool submit(const Context &ctx, const {old}::Args &args) const {{
    return route && route.run(ctx, tensors(args), attributes(args));
  }}
}};"""


def render(catalog, paths):
    text = ['#pragma once', '#include "profile.h"']
    views = []
    for path in paths:
        spec = json.loads(path.read_text(encoding="utf-8"))
        keys = ("id", "version", "overload")
        rows = [r for r in catalog if all(r.get("canonical_contract", {}).get(k) == spec[k]
                                          for k in keys)]
        if not rows:
            raise ValueError(f"missing canonical mapping for {path}")
        text.append(f'#include <infini/ops/contracts/{spec["functional_name"]}.h>')
        for row in rows:
            # Never infer what an omitted default or a dynamic value means.
            # Retain the old object for such overloads.
            attrs = row["compatibility_mapping"]["projection"].get("canonical_attributes", {})
            if any("literal" in v for v in attrs.values()):
                continue
            views.append(projection(spec, row))
    return "\n".join(text + ["namespace infini::ops::compat {", *views, "}", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("contracts", nargs="+", type=Path)
    args = parser.parse_args()
    result = render(json.loads(args.catalog.read_text(encoding="utf-8")), args.contracts)
    if not args.output.exists() or args.output.read_text(encoding="utf-8") != result:
        args.output.write_text(result, encoding="utf-8")
