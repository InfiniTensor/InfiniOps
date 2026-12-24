"""Generate qualified overload routes from generate_compat's validated catalog."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import re


class LegacyOnly(Exception):
    """A valid forward mapping has no audited inverse for this kind of value."""


def projection(spec, row, siblings=()):
    facade = row["compatibility_mapping"]
    mapping = facade["projection"]
    if mapping["execution"] != "native_overload":
        raise ValueError("expected a native projection")
    config = facade["provider_qualification"].get("native_config", {})
    cls = row["class_name"]
    old = cls + "Overload" + str(row["execution_family"]["overload_index"])
    new = spec["cpp_name"]
    if not all(re.fullmatch("[a-zA-Z_][a-zA-Z_0-9]*", s) for s in (old, new)):
        raise ValueError("invalid projection identifier")
    canonical = (cls if cls == new else cls + "To" + new) + "CanonicalMapping"

    args = mapping["arguments"]
    positions = {a["name"]: i for i, a in enumerate(args)}
    used = set()
    guards, assignments, inverse, modes = [], [], [], []

    def ref(name):
        if name not in positions or name in used:
            raise ValueError("missing or duplicate mapped argument")
        used.add(name)
        return f"std::get<{positions[name]}>(args)"

    inputs = []
    for tensor in spec["tensors"]:
        source = mapping["canonical_arguments"][tensor["name"]]
        if source is None and tensor.get("optional"):
            inputs.append("std::nullopt")
        elif isinstance(source, str):
            inputs.append(ref(source))
        elif tensor.get("optional") and isinstance(source, dict):
            name = source["argument"]
            value = ref(name)
            inputs.append(f"projected_optional({value})")
            inverse.append((positions[name], value))
        else:
            raise LegacyOnly("tensor_conversion")

    invocation = mapping.get("canonical_invocation", {})
    if sorted(positions[n] for n in invocation.values()) != sorted(row["dynamic_arguments"]):
        raise LegacyOnly("dynamic_argument_mismatch")
    for field in spec.get("invocation", []):
        inputs.append(ref(invocation[field["name"]]))

    for name in mapping.get("fixed_arguments", {}):
        guards.append(f"if ({ref(name)}.has_value()) return false;")
    for name, field in mapping.get("metadata_arguments", {}).items():
        source = ref(name)
        target = f'std::get<{positions[mapping["canonical_arguments"][field]]}>(args)'
        guards.append(f"if (!projection_equal({source}, {target})) return false;")
    for name in mapping.get("derived_arguments", {}):
        inverse.append((positions[name], ref(name)))

    state = config_bind = ""
    if config:
        typ = config["type"]
        fields = ", ".join("attrs." + key for key in config["attributes"])
        state = f"\n  decltype(projection_values({typ}{{}})) saved{{}};"
        config_bind = f"""
    if (typeid(config) == typeid(Config)) saved = projection_values({typ}{{}});
    else if (typeid(config) == typeid({typ})) saved = projection_values(static_cast<const {typ}&>(config));
    else return;"""
        assignments.append(f"std::tie({fields}) = saved;")

    defaults = False
    for field in spec["attributes"]:
        key = field["name"]
        if key in config.get("attributes", ()):
            continue
        source = mapping["canonical_attributes"][key]
        if set(source) == {"literal", "type"}:
            if source["type"] != field["type"] or source["literal"] != field["default"]:
                raise ValueError("mapped literal differs from contract")
            # Use the public generated initializer, including its exact scalar type.
            defaults = True
            continue
        if set(source) in ({"argument"}, {"optional_argument"}):
            value = ref(next(iter(source.values())))
        elif set(source) == {"argument", "native_conversion"}:
            name = source["argument"]
            index = positions[name]
            native, public = args[index]["type"], field["type"]
            value = ref(name)
            if native in ("size_t", "std::size_t") and public == "int64_t":
                guards.append(f"if ({value} > static_cast<std::size_t>((std::numeric_limits<int64_t>::max)())) return false;")
                value = f"static_cast<int64_t>({value})"
            elif native == f"std::optional<{public}>" and public == "double":
                guards.append(f"if (!{value}) return false;")
                value = f"*{value}"
            elif native == "std::string" and public == "bool" and not modes:
                modes.append((key, index, value))
                value = "false"
            else:
                raise LegacyOnly("attribute_conversion")
            inverse.append((index, f"std::get<{index}>(args)"))
        else:
            raise LegacyOnly("unknown_attribute_projection")
        assignments.append(f"attrs.{key} = {value};")
    if used != set(positions):
        raise ValueError("incomplete projection")

    body = guards + [f'const View::Args inputs{{{", ".join(inputs)}}};', 'View::Attrs attrs{};', *assignments]
    # A profile sharing just the facade has no private forward conversion
    # helpers. Do not guess an inverse or import the other product's code.
    slot = facade.get("projection_slot", f"{canonical}::default_implementation_index")
    if "projection_slot" in facade and (inverse or config):
        raise LegacyOnly("requires_native_adapter")
    if inverse:
        # Only the canonical preparation overload exposes a forward projector.
        # Validate before invoking helpers that index dimensions. Probe both
        # encodings of a binary attribute without embedding legacy spellings.
        body.append(f"static_assert(std::is_same_v<{canonical}::Invocation, {old}>);")
        valid = "View::validate(ctx, inputs, attrs, execution)"
        encode = f"{canonical}::arguments(inputs, attrs)"
        for key, index, value in modes:
            body.append(f"if (!{valid} || std::get<{index}>({encode}) != {value}) attrs.{key} = true;")
        body.extend([f"if (!{valid}) return false;", f"const auto encoded = {encode};"])
        for index, value in inverse:
            encoded = f"std::get<{index}>(encoded)"
            equal = (f"projection_equal({encoded}, {value})" if "Tensor" in args[index]["type"]
                     else f"({encoded} == {value})")
            body.append(f"if (!{equal}) return false;")
    body.append("return accept(inputs, attrs);")
    lines = "\n    ".join(body)
    category = ("config" if config else "dynamic" if invocation else "checked_inverse" if inverse else
                "guarded" if guards else "defaults" if defaults else "direct")
    # A short constructor may provide a literal default while its invocation
    # uses the attributes stored by the long constructor. Never infer this
    # from similar signatures (another facade may use a fixed literal).
    cross, declarations, remember = "", "", ""
    for other in siblings:
        if other is row or other["class_name"] != cls or other.get("canonical_contract") != row["canonical_contract"]:
            continue
        alternate = other["compatibility_mapping"]["projection"]
        inherit = alternate.get("invoke_with_prepared_attributes")
        if not (inherit or mapping.get("invoke_with_prepared_attributes")):
            continue
        if config or category not in ("direct", "defaults"):
            raise ValueError("prepared defaults require direct attribute mappings")
        target = cls + "Overload" + str(other["execution_family"]["overload_index"])
        declarations += f"template <> inline constexpr bool projects_invocation<{old}, {target}> = true;\n"
        if inherit and not remember:
            state += "\n  View::Attrs prepared{};"
            remember = " prepared = attrs;"
        cross += f"""
  bool submit(const Context &ctx, const {target}::Args &args) const {{
    return route && ProjectedRoute<Concrete, {target}>{{}}.project(
        ctx, args, true, [&](const auto &inputs, [[maybe_unused]] const auto &attrs) {{
          return route.run(ctx, inputs, {"prepared" if inherit else "attrs"});
        }});
  }}"""
    code = declarations + f"""template <class Concrete> struct ProjectedRoute<Concrete, {old}> {{
  static constexpr bool available = true;
  using View = contracts::{new};
  using LegacyArgs = {old}::Args;
  ProjectedPlan<View> route;{state}
  template<class Accept>
  bool project([[maybe_unused]] const Context &ctx, const LegacyArgs &args,
                      [[maybe_unused]] bool execution, Accept accept) const {{
    {lines}
  }}
  void bind(const Context &ctx, const LegacyArgs &args, Preparation purpose,
            bool graph, std::size_t slot, [[maybe_unused]] const Config &config) {{
    if (slot != {slot}) return;{config_bind}
    project(ctx, args, false, [&](const auto &inputs, const auto &attrs) {{
      route.bind(ctx, inputs, attrs, purpose, graph);{remember}
      return true;
    }});
  }}
  void disable() noexcept {{ route.disable(); }}
  bool submit(const Context &ctx, const LegacyArgs &args) const {{
    return route && project(ctx, args, true, [&](const auto &inputs, const auto &attrs) {{
      return route.run(ctx, inputs, attrs);
    }});
  }}{cross}
}};"""
    return category, code


def identity(spec):
    return spec["id"], spec["version"], spec["overload"]


def generate(catalog, paths):
    # Use the same expanded signatures and identities as the public SDK.
    module = importlib.util.spec_from_file_location(
        "_projection_contracts", Path(__file__).resolve().parents[2] / "tools/generate_contracts.py")
    contracts = importlib.util.module_from_spec(module)
    module.loader.exec_module(contracts)
    selected = {identity(spec): spec for spec in contracts.load_catalog(paths)}
    headers = set()
    text = ['namespace infini::ops::compat {', """
inline bool projection_equal(const Tensor &a, const Tensor &b) {
  return a.data() == b.data() && a.device() == b.device() && a.dtype() == b.dtype() &&
         a.shape() == b.shape() && a.strides() == b.strides();
}
inline bool projection_equal(const std::optional<Tensor> &a, const std::optional<Tensor> &b) {
  return (!a && !b) || (a && b && projection_equal(*a, *b));
}
// Only a canonical, exactly round-tripped empty sentinel can represent absence.
inline std::optional<Tensor> projected_optional(const Tensor &value) {
  if (!value.data() && value.ndim() == 1 && value.size(0) == 0) return std::nullopt;
  return value;
}"""]
    rows = []
    for row in catalog:
        record = {"key": row["key"]}
        rows.append(record)
        if "legacy_unsupported" in row:
            record.update(status="unsupported", reason=row["legacy_unsupported"])
        elif "canonical_contract" not in row:
            record.update(status="unmapped")
        else:
            contract = row["canonical_contract"]
            record["contract"] = contract
            spec = selected.get(identity(contract))
            if spec is None:
                record.update(status="disabled")
                continue
            raw = contracts.canonical_contract(spec)
            if hashlib.sha256(raw.encode()).hexdigest() != contract["hash"]:
                raise ValueError(f"stale canonical contract: {identity(contract)}")
            try:
                category, code = projection(spec, row, catalog)
            except LegacyOnly as reason:
                record.update(status="legacy_only", reason=str(reason))
            else:
                record.update(status="generated", category=category)
                if "projection_slot" in row["compatibility_mapping"]:
                    headers.add(f'#include <infini/ops/contracts/{spec["functional_name"]}.h>')
                qualification = row["compatibility_mapping"]["provider_qualification"]
                if qualification.get("native_config"):
                    header = Path(qualification["header"]).with_name("projection.h").as_posix()
                    headers.add(f"#include <{header}>")
                text.append(code)
    report = {"counts": dict(Counter(r["status"] for r in rows)),
              "generated_by_kind": dict(Counter(r["category"] for r in rows if "category" in r)),
              "overloads": rows}
    prefix = ['#pragma once', '#include "profile.h"', '#include <limits>', *sorted(headers)]
    return "\n".join([*prefix, *text, "}", ""]), report


def write_changed(path, text):
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("contracts", nargs="*", type=Path)
    parser.add_argument("--contracts-root", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.contracts_root:
        args.contracts.extend(sorted(args.contracts_root.rglob("*.json")))
    result, report = generate(json.loads(args.catalog.read_text(encoding="utf-8")), args.contracts)
    write_changed(args.output, result)
    if args.report:
        write_changed(args.report, json.dumps(report, indent=2) + "\n")
