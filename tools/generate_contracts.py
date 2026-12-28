#!/usr/bin/env python3
"""Compile typed tensor contracts with versioned pure C++ validation rules.

The original binary-broadcast schema remains byte-stable. Rule extensions declare
metadata constraints in a versioned C++ function; the JSON is not a program.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re

_device_spec = importlib.util.spec_from_file_location(
    "_infiniops_device_catalog", Path(__file__).resolve().with_name("device_catalog.py")
)
_device_catalog = importlib.util.module_from_spec(_device_spec)
_device_spec.loader.exec_module(_device_catalog)
cpp_enum = _device_catalog.cpp_enum
device_names = _device_catalog.device_names


RULE_DTYPES = {
    "bool": "kBool",
    "float16": "kFloat16",
    "bfloat16": "kBFloat16",
    "float32": "kFloat32",
    "float64": "kFloat64",
    "int8": "kInt8",
    "int16": "kInt16",
    "int32": "kInt32",
    "int64": "kInt64",
    "uint8": "kUInt8",
    "uint16": "kUInt16",
    "uint32": "kUInt32",
    "uint64": "kUInt64",
}
ATTRIBUTE_TYPES = {
    "float", "double", "bool", "int", "int64_t", "std::optional<int>",
    "std::optional<int64_t>", "std::optional<float>", "std::optional<double>",
    "std::vector<int64_t>", "std::optional<std::vector<int64_t>>",
    "std::optional<bool>", "std::string", "std::optional<std::string>",
    "std::vector<double>", "std::optional<std::vector<double>>",
    "std::vector<bool>", "std::optional<std::vector<bool>>",
}


INVOCATION_TYPES = {"bool", "int", "int64_t", "float", "double",
                    "std::optional<int64_t>", "std::optional<double>"}


def functional_args_overloads(cls, fn, contract, attr_default):
    """Named tensor bundles avoid long positional calls without new dispatch."""
    return f'''using {cls}Args = contracts::{contract}::Args;
inline Support can_prepare_{fn}(const Context& ctx, const {cls}Args& args,
                                {cls}Attrs attrs{attr_default}, const Policy& policy = {{}}) {{
  return sdk::global_registry().can_prepare<contracts::{contract}>(ctx, args, attrs, policy);
}}
inline {cls}Plan prepare_{fn}_args(const Context& ctx, const {cls}Args& args,
                              {cls}Attrs attrs{attr_default}, const Policy& policy = {{}}) {{
  return sdk::global_registry().prepare<contracts::{contract}>(ctx, args, attrs, policy);
}}
inline void {fn}_args(const Context& ctx, const {cls}Args& args,
                 {cls}Attrs attrs{attr_default}, const Policy& policy = {{}}) {{
  const auto& registry = sdk::global_registry();
  registry.invoke<contracts::{contract}>(ctx, args, attrs, policy);
}}
'''


def managed_interface(cls, fn, tensors, attr_default):
    # Dependent types keep the low-level contract usable with older RT SDKs.
    # Bind while the Storage and its read/write capability are still available.
    params, views = [], []
    for t in tensors:
        name = t["name"]
        kind = "Input" if t["access"] == "read" else "Output"
        if t.get("optional"):
            kind = "Optional" + kind
        elif t.get("list"):
            kind += "List"
        params.append(f"typename Execution::{kind} {name}")
        host = 'true' if t.get("placement") else 'false'
        method = "read" if t["access"] == "read" else "write"
        views.append(f"binding.{method}({name}, {host})")
    bind = ", ".join(views)
    params = ", ".join(params)
    return f'''namespace infini::ops::managed {{
template<class Execution>
inline auto prepare_{fn}(const Execution& ctx, {params},
                         contracts::{cls}::Attrs attrs{attr_default}, const Policy& policy = {{}}) {{
  return ctx.template prepare<contracts::{cls}>([&](auto& binding) {{
    return contracts::{cls}::Args{{{bind}}};
  }}, attrs, policy);
}}
template<class Execution>
inline void {fn}(const Execution& ctx, {params},
                 contracts::{cls}::Attrs attrs{attr_default}, const Policy& policy = {{}}) {{
  ctx.template invoke<contracts::{cls}>([&](auto& binding) {{
    return contracts::{cls}::Args{{{bind}}};
  }}, attrs, policy);
}}
}} // namespace infini::ops::managed
'''


def functional_interface(cls, fn, params, names, *, namespace="functional", contract=None, attr_default=" = {}"):
    contract = contract or cls
    return f'''namespace infini::ops::{namespace} {{
using {cls}Attrs = contracts::{contract}::Attrs;
using {cls}Plan = sdk::Plan<contracts::{contract}>;
{functional_args_overloads(cls, fn, contract, attr_default)}inline {cls}Plan prepare_{fn}(const Context& ctx, {params},
                              {cls}Attrs attrs{attr_default}, const Policy& policy = {{}}) {{
  return sdk::global_registry().prepare<contracts::{contract}>(ctx, {{{", ".join(names)}}}, attrs, policy);
}}
inline void {fn}(const Context& ctx, {params},
                 {cls}Attrs attrs{attr_default}, const Policy& policy = {{}}) {{
  {fn}_args(ctx, {{{", ".join(names)}}}, attrs, policy);
}}
}} // namespace infini::ops::{namespace}
'''


def attribute_literal(cpp_type, value):
    if cpp_type == "std::string" and isinstance(value, str):
        # Fixed-width octal escapes preserve UTF-8 bytes, including embedded
        # NULs. No part of the string is interpreted as C++ source.
        data = value.encode("utf-8")
        escaped = "".join(f"\\{byte:03o}" for byte in data)
        return f'std::string("{escaped}", {len(data)})'
    if cpp_type in {"std::vector<int64_t>", "std::vector<bool>", "std::vector<double>"} and isinstance(value, list):
        inner = cpp_type[len("std::vector<"):-1]
        return cpp_type + "{" + ", ".join(attribute_literal(inner, item) for item in value) + "}"
    if cpp_type.startswith("std::optional<"):
        if value is None:
            return "std::nullopt"
        inner = attribute_literal(cpp_type[len("std::optional<"):-1], value)
        return f"{cpp_type}{{{inner}}}"
    if cpp_type == "bool" and type(value) is bool:
        return "true" if value else "false"
    if cpp_type == "int" and type(value) is int and -(1 << 31) <= value < (1 << 31):
        return "(-2147483647 - 1)" if value == -(1 << 31) else str(value)
    if cpp_type == "int64_t" and type(value) is int and -(1 << 63) <= value < (1 << 63):
        return "(-9223372036854775807LL - 1LL)" if value == -(1 << 63) else f"{value}LL"
    if cpp_type in ("float", "double") and type(value) in (int, float) and abs(value) <= 3.4028234663852886e38:
        return repr(float(value)) + ("f" if cpp_type == "float" else "")
    raise ValueError(f"attribute value outside {cpp_type} domain")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_object
    )


def contract_key(spec):
    return f"{spec['id']}@{spec['version']}:{spec['overload']}"

def tensor_cpp_type(tensor):
    if tensor.get("list", False):
        return "std::vector<Tensor>"
    return "std::optional<Tensor>" if tensor.get("optional", False) else "Tensor"


CPP_KEYWORDS = set(
        "alignas alignof and and_eq asm auto bitand bitor bool break case catch char char16_t char32_t class compl const constexpr const_cast continue decltype default delete do double dynamic_cast else enum explicit export extern false float for friend goto if inline int long mutable namespace new noexcept not not_eq nullptr operator or or_eq private protected public register reinterpret_cast return short signed sizeof static static_assert static_cast struct switch template this thread_local throw true try typedef typeid typename union unsigned using virtual void volatile wchar_t while xor xor_eq".split()
    )
RESERVED = CPP_KEYWORDS | {"all"}


def _tensor_field(field):
    if isinstance(field, str):
        return {"name": field, "access": "read"}
    if isinstance(field, dict):
        roles = field.keys() & {"read", "write", "readwrite"}
        if len(roles) == 1 and field.keys() - roles <= {"optional", "list", "placement"}:
            role, = roles
            return {"name": field[role], "access": role,
                    **{k: v for k, v in field.items() if k != role}}
    raise ValueError("signature expects an input name or one read/write/readwrite field")


def _signature_defaults(spec):
    if not isinstance(spec.get("id"), str) or not spec["id"].split(".")[-1]:
        raise ValueError("invalid signature contract ID")
    name = spec["id"].split(".")[-1]
    return {"functional_name": name,
            "cpp_name": "".join(word.capitalize() for word in name.split("_")),
            "devices": ["any"], "strides": "nonnegative", "output_aliasing": "disjoint",
            "attributes": []}


def expand_rule(spec):
    # Expand before validation and hashing, including in the release checker.
    if "elementwise" in spec:
        spec = spec.copy()
        kind = spec.pop("elementwise")
        if kind not in ("unary", "binary"):
            raise ValueError("elementwise must be unary or binary")
        if set(spec) & {"rule", "tensors", "signature", "overload", "attributes", "invocation"}:
            raise ValueError("elementwise fixes the signature, use a full contract for custom arguments")
        if spec.get("output_aliasing", "disjoint") not in ("disjoint", "disjoint_or_exact_input"):
            raise ValueError("elementwise permits only disjoint or exact input aliasing")
        inputs = ["input"] if kind == "unary" else ["input", "other"]
        spec["overload"] = "Tensor." * len(inputs) + "out"
        spec["signature"] = inputs + [{"write": "out"}]
        spec["rule"] = kind + "_pointwise_v1"
    # A versioned filename supplies the namespace and revision. A shared
    # header may export several validators under distinct function names.
    if "signature" in spec and "rule" not in spec:
        # A local validator has the functional name and the initial rule revision.
        # Never select the newest file on disk. A change of revision is explicit.
        stem = spec.get("functional_name", _signature_defaults(spec)["functional_name"])
        if not isinstance(stem, str):
            raise ValueError("invalid functional name")
        spec = {**spec, "rule": stem + "_v1"}
    rule = spec.get("rule")
    if isinstance(rule, dict) and set(rule) == {"file", "function"}:
        stem, function = rule["file"], rule["function"]
        if not isinstance(function, str) or not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", function):
            raise ValueError("invalid rule function")
    else:
        stem, function = rule, None
    if isinstance(stem, str):
        match = re.fullmatch(r"([a-z][a-z0-9_]*)_v([1-9][0-9]*)", stem)
        if match:
            spec = {**spec, "rule": {
                "header": f"infini/ops/rules/{stem}.h",
                "symbol": f"infini::ops::rules::{function or match[1]}",
                "version": int(match[2]),
            }}
    if "signature" in spec:
        if "tensors" in spec or not isinstance(spec["signature"], list) or not spec["signature"]:
            raise ValueError("signature requires an ordered list instead of tensors")
        if spec.get("rule") == {"builtin": "binary_broadcast"}:
            # Preserve the original by-value ABI and serialized identity.
            spec = {**spec, "rule": "binary_broadcast"}
        elif not isinstance(spec.get("rule"), dict):
            raise ValueError("signature requires a versioned rule")
        spec = {**_signature_defaults(spec), **spec}
        spec["tensors"] = [_tensor_field(field) for field in spec.pop("signature")]
    return spec


def compact_contract(spec, *, local_rule=False):
    """Export an editable standalone declaration, never a link to another op."""
    rule = spec["rule"]
    defaults = _signature_defaults(spec)
    result = {k: v for k, v in spec.items() if k not in defaults or defaults[k] != v}
    fields = []
    for tensor in result.pop("tensors"):
        role, name = tensor["access"], tensor["name"]
        options = {k: v for k, v in tensor.items() if k not in ("name", "access")}
        fields.append(name if role == "read" and not options else {role: name, **options})
    result["signature"] = fields
    if not isinstance(rule, dict):
        result["rule"] = {"builtin": rule}
    else:
        stem = Path(rule["header"]).stem
        function = rule["symbol"].split("::")[-1]
        for short in (stem, {"file": stem, "function": function}):
            if expand_rule({"rule": short})["rule"] == rule:
                result["rule"] = short
                break
        if local_rule and result["rule"] == spec["functional_name"] + "_v1":
            del result["rule"]
    if expand_rule(result) != spec:
        raise ValueError("contract cannot be shortened without changing its identity")
    return result


def read_contract(path):
    spec = read_json(path)
    if isinstance(spec, dict):
        spec = expand_rule(spec)
    expected = {
        "id",
        "version",
        "cpp_name",
        "functional_name",
        "overload",
        "tensors",
        "attributes",
        "rule",
        "dtypes",
        "devices",
        "strides",
        "output_aliasing",
        "semantics",
        "limits",
    }
    if not isinstance(spec, dict) or set(spec) - {"invocation", "published_names", "functional"} != expected:
        raise ValueError("unknown or missing contract fields")
    if type(spec["version"]) is not int or not 1 <= spec["version"] <= 0xffffffff:
        raise ValueError("invalid contract version")
    if not isinstance(spec["id"], str) or not re.fullmatch(
        r"[A-Za-z_][A-Za-z_0-9.]*", spec["id"]
    ):
        raise ValueError("invalid contract ID")
    if not isinstance(spec["overload"], str) or not re.fullmatch(
        r"[A-Za-z_0-9.]+", spec["overload"]
    ):
        raise ValueError("invalid overload ID")
    extension = isinstance(spec["rule"], dict)
    invocation = spec.get("invocation", [])
    if "invocation" in spec and (not extension or not isinstance(invocation, list) or not invocation):
        raise ValueError("invocation fields require a versioned rule")
    for field in invocation:
        if (not isinstance(field, dict) or set(field) != {"name", "type", "default"}
            or not isinstance(field["type"], str)
            or field["type"] not in INVOCATION_TYPES):
            raise ValueError("unsupported invocation scalar")
        attribute_literal(field["type"], field["default"])
    if (
        not isinstance(spec["tensors"], list)
        or not spec["tensors"]
        or not isinstance(spec["attributes"], list)
        or (
            not extension and (len(spec["tensors"]) != 3 or len(spec["attributes"]) > 1)
        )
    ):
        raise ValueError("invalid tensor or attribute cardinality")
    for tensor in spec["tensors"]:
        if (
            not isinstance(tensor, dict)
            or set(tensor) - {"optional", "list", "placement"} != {"name", "access"}
            or ("placement" in tensor and (not extension or tensor.get("list", False) or
                tensor["access"] != "read" or tensor["placement"] not in ("host", "host_or_execution")))
            or ("optional" in tensor and (
                not extension or type(tensor["optional"]) is not bool))
            or ("list" in tensor and (not extension or type(tensor["list"]) is not bool))
            or (tensor.get("list", False) and tensor.get("optional", False))
            or tensor["access"] not in ("read", "write", "readwrite")
        ):
            raise ValueError("unsupported tensor fields")
    roles = spec.get("functional", {})
    if "functional" in spec:
        if (not extension or not isinstance(roles, dict) or not roles
                or set(roles) - {"required", "empty_outputs", "complex_inputs", "complex_outputs", "uses_rng"}
                or type(roles.get("uses_rng", False)) is not bool):
            raise ValueError("unsupported functional roles")
        for role, access in (("complex_inputs", "read"), ("complex_outputs", "write"),
                             ("empty_outputs", "write"), ("required", None)):
            slots = roles.get(role, [])
            domain = {t.get("name") for t in (spec["tensors"] if access else spec["attributes"])
                      if isinstance(t, dict) and (not access or t["access"] == access)}
            if (not isinstance(slots, list) or not all(isinstance(s, str) and s in domain for s in slots)
                    or len(set(slots)) != len(slots)):
                raise ValueError(f"invalid functional role: {role}")
    for attr in spec["attributes"]:
        if (
            not isinstance(attr, dict)
            or set(attr) - {"equality"} != ({"name", "type"} if attr.get("name") in roles.get("required", [])
                                           else {"name", "type", "default"})
            or not isinstance(attr["type"], str)
            or attr["type"] not in (ATTRIBUTE_TYPES if extension else ("double",))
        ):
            raise ValueError("unsupported attribute type or fields")
        if "equality" in attr and (
            not extension or attr["type"] not in ("float", "double")
            or attr["equality"] != "representation"
        ):
            raise ValueError("unsupported attribute equality policy")
        if "default" in attr:
            attribute_literal(attr["type"], attr["default"])
    if extension:
        rule = spec["rule"]
        if (
            set(rule) != {"header", "symbol", "version"}
            or type(rule["version"]) is not int
            or not 1 <= rule["version"] <= 0xffffffff
            or not isinstance(rule["header"], str)
            or not re.fullmatch(
                r"[A-Za-z_][A-Za-z_0-9]*(?:/[A-Za-z_][A-Za-z_0-9]*)*\.h", rule["header"]
            )
            or not isinstance(rule["symbol"], str)
            or not re.fullmatch(
                r"[A-Za-z_][A-Za-z_0-9]*(?:::[A-Za-z_][A-Za-z_0-9]*)+", rule["symbol"]
            )
        ):
            raise ValueError("invalid versioned validation rule reference")
        if any(part in CPP_KEYWORDS for part in rule["symbol"].split("::")):
            raise ValueError("C++ keyword in rule symbol")
        for field, allowed in (
            ("dtypes", RULE_DTYPES),
            ("devices", set(device_names()) | {"any"}),
        ):
            values = spec[field]
            if (
                not isinstance(values, list)
                or not values
                or any(not isinstance(x, str) or x not in allowed for x in values)
                or len(set(values)) != len(values)
            ):
                raise ValueError("invalid rule type/device domain")
        if "any" in spec["devices"] and spec["devices"] != ["any"]:
            raise ValueError("device-agnostic domain cannot mix any with named devices")
        if spec["strides"] != "nonnegative" or spec["output_aliasing"] not in (
            "disjoint",
            "disjoint_or_exact_input",
            "overlap_with_input_snapshot",
        ):
            raise ValueError("unsupported rule storage policy")
    elif (
        spec["rule"] != "binary_broadcast"
        or spec["dtypes"] != ["float32"]
        or spec["devices"] != ["cpu"]
        or spec["strides"] != "nonnegative"
        or spec["output_aliasing"] != "disjoint"
        or [x["access"] for x in spec["tensors"]] != ["read", "read", "write"]
    ):
        raise ValueError("contract uses a rule or type outside the supported subset")
    if "published_names" in spec:
        published = spec["published_names"]
        if (not isinstance(published, dict) or set(published) - {"rule_function"} != {"cpp_name", "functional_name"}
                or any(not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name)
                       or name in RESERVED for name in published.values())):
            raise ValueError("invalid published binding names")
        if "rule_function" in published and (
                not extension or not isinstance(spec["functional_name"], str)
                or published["rule_function"] != published["functional_name"]
                or rule["symbol"] != "infini::ops::rules::" + spec["functional_name"]):
            raise ValueError("only a validator named after the binding can follow its rename")
    names = [
        spec["cpp_name"],
        spec["functional_name"],
        *[t["name"] for t in spec["tensors"]],
        *[a["name"] for a in spec["attributes"]],
        *[a["name"] for a in invocation],
    ]
    if any(
        not isinstance(name, str)
        or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name)
        or name in RESERVED
        for name in names
    ):
        raise ValueError("invalid or reserved C++ identifier")
    if spec["functional_name"].lower() == "all":
        raise ValueError("functional name conflicts with the aggregate header")
    if spec["cpp_name"] in {"Args", "Attrs", "Metadata", "Tensor", "TensorMetadata",
                            "TensorListMetadata", "Device", "DataType", "Support", "Context",
                            "Policy", "RuleTraits", "RuleQuery", "id", "overload", "version",
                            "key", "hash", "metadata", "validate", "rule_version",
                            "matches_metadata", "traits_for", "permits_exact_input_alias"}:
        raise ValueError("C++ type conflicts with a generated binding")
    if {"name", "attributes", "invocation"}.intersection(t["name"] for t in spec["tensors"]):
        raise ValueError("tensor argument conflicts with suite metadata")
    arguments = [x["name"] for x in spec["tensors"] + spec["attributes"] + invocation]
    if len(set(arguments)) != len(arguments):
        raise ValueError("duplicate argument name")
    if set(arguments) & {
        "rhs",
        "ctx",
        "attrs",
        "policy",
        "plan",
        "registry",
        "provider",
    }:
        raise ValueError("argument name conflicts with generated interface bindings")
    if not isinstance(spec["semantics"], str) or not isinstance(spec["limits"], str):
        raise ValueError("semantics and limits must be strings")
    return spec


def write_changed(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


def serialized(spec):
    return json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False)


def wire_contract(spec):
    """Keep pre-rename fingerprints without changing argument or rule semantics."""
    if "published_names" not in spec:
        return spec
    wire = dict(spec)
    original = wire.pop("published_names")
    wire["cpp_name"] = original["cpp_name"]
    wire["functional_name"] = original["functional_name"]
    if "rule_function" in original:
        wire["rule"] = dict(spec["rule"], symbol="infini::ops::rules::" + original["rule_function"])
    return wire


def canonical_contract(spec):
    return serialized(wire_contract(spec))


def emit(spec, source_name, output):
    canonical = canonical_contract(spec)
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    cls, fn = spec["cpp_name"], spec["functional_name"]
    names = [t["name"] for t in spec["tensors"]]
    # Only the frozen shorthand uses the original by-value function ABI.
    # Keep the wire declaration intact for its digest and installed manifest.
    compact = isinstance(spec["rule"], str)
    rule = spec["rule"] if not compact else {
        "header": "infini/ops/rules/binary_broadcast.h",
        "symbol": "infini::ops::rules::binary_broadcast", "version": 1,
    }
    invocation = spec.get("invocation", [])
    # Function parameters and aggregate initialization must agree. A required
    # field must never silently acquire a C++ zero or an unrelated dtype.
    attributes = spec["attributes"]
    last_required = max((i for i, a in enumerate(attributes) if "default" not in a), default=-1)
    attr_default = " = {}" if last_required < 0 else ""
    if last_required < 0:
        fields = "\n    ".join(
            f"{a['type']} {a['name']} = {attribute_literal(a['type'], a['default'])};"
            for a in attributes
        )
    else:
        fields = "\n    ".join(f"{a['type']} {a['name']};" for a in attributes)
        parameters, initializers = [], []
        for i, a in enumerate(attributes):
            default = "" if i <= last_required else " = " + attribute_literal(a["type"], a["default"])
            parameters.append(f"{a['type']} arg{i}{default}")
            initializers.append(f"{a['name']}(std::move(arg{i}))")
        fields += f"\n    Attrs({', '.join(parameters)}) : {', '.join(initializers)} {{}}"
    comparisons, bitwise = [], []
    for attribute in spec["attributes"]:
        name = attribute["name"]
        value = f"{name} == rhs.{name}"
        exact = (f"std::memcmp(&{name}, &rhs.{name}, sizeof({name})) == 0"
                 if attribute["type"] in ("float", "double") else value)
        bitwise.append(exact)
        comparisons.append(exact if attribute.get("equality") == "representation" else value)
    equals = " && ".join(comparisons) or "true"
    if comparisons != bitwise:
        equals = f"RuleTraits::representation ? {' && '.join(bitwise)} : {equals}"
    equality_header = ("#include <cstring>\n" if any(
        a["type"] in ("float", "double") for a in spec["attributes"]
    ) else "")
    rhs = "rhs" if spec["attributes"] else "/*rhs*/"
    # Only the synchronous functional parameters borrow. Public Args still
    # owns each RT TensorView and Plan retains its independent metadata.
    has_optional = any(t.get("optional", False) for t in spec["tensors"])
    has_list = any(t.get("list", False) for t in spec["tensors"])
    composite_metadata = has_optional or has_list
    visits = []
    for tensor in spec["tensors"]:
        name = tensor["name"]
        access = tensor["access"]
        value = f"args.{name}"
        prefix = ""
        if tensor.get("list"):
            prefix, value = f"for (const auto& t : {value}) ", "t"
        elif tensor.get("optional"):
            prefix, value = f"if ({value}) ", "*" + value
        visits.append(f'{prefix}visit("{name}", {value}, "{access}");')
    visit_body = "\n    ".join(visits)
    params = ", ".join(f"const {tensor_cpp_type(t)}& {t['name']}" for t in spec["tensors"])
    if compact:
        params = ", ".join(f"Tensor {name}" for name in names)
    metadata_fields, metadata_values, metadata_matches, tensor_pointers = [], [], [], []
    for i, tensor in enumerate(spec["tensors"]):
        name = tensor["name"]
        optional = tensor.get("optional", False)
        stored = f"std::get<{i}>(stored)" if composite_metadata else f"stored[{i}]"
        if tensor.get("list", False):
            metadata_fields.append("TensorListMetadata")
            metadata_values.append(f"tensor_list_metadata(args.{name})")
            metadata_matches.append(f"matches_tensor_list_metadata(args.{name}, {stored})")
            continue
        metadata_fields.append("std::optional<TensorMetadata>" if optional else "TensorMetadata")
        metadata_values.append(
            f"args.{name} ? std::optional<TensorMetadata>(*args.{name}) : std::nullopt"
            if optional else f"TensorMetadata(args.{name})")
        access = f"args.{name}->" if optional else f"args.{name}."
        stored_access = f"{stored}->" if optional else f"{stored}."
        match = (f"{access}shape() == {stored_access}shape && {access}strides() == {stored_access}strides && "
                 f"{access}dtype() == {stored_access}dtype && {access}device() == {stored_access}device")
        if optional:
            match = f"(args.{name}.has_value() == {stored}.has_value() && (!args.{name} || ({match})))"
        metadata_matches.append(match)
        tensor_pointers.append(f"(args.{name} ? &*args.{name} : nullptr)" if optional else "&args." + name)
    metadata = ", ".join(metadata_values)
    metadata_type = (f"std::tuple<{', '.join(metadata_fields)}>" if composite_metadata
                     else f"std::array<TensorMetadata, {len(names)}>")
    args_fields = " ".join(f"{tensor_cpp_type(t)} {t['name']};" for t in spec["tensors"])
    for field in invocation:
        default = attribute_literal(field["type"], field["default"])
        args_fields += f" {field['type']} {field['name']} = {default};"
    dtypes = " || ".join(
        "infini::ops::detail::is_boolean_dtype(tensor->dtype())" if dtype == "bool"
        else f"tensor->dtype() == DataType::{RULE_DTYPES[dtype]}"
        for dtype in spec["dtypes"]
    )
    dtype_header = "#include <infini/ops/detail/dtype.h>\n" if "bool" in spec["dtypes"] else ""
    devices = (
        "true"
        if spec["devices"] == ["any"]
        else " || ".join(
            f"ctx.device.type() == Device::Type::{cpp_enum(x)}"
            for x in spec["devices"]
        )
    )
    tensors = ", ".join(tensor_pointers)
    matches = " && ".join(metadata_matches)
    rank_check = ('if (!::infini::ops::detail::has_matching_strides(*tensor)) '
                  'return Support::No("shape/stride cardinality mismatch");')
    skip_absent = "\n      if (!tensor) continue;" if has_optional else ""
    validation = f'''    for (const Tensor* tensor : {{{tensors}}}) {{{skip_absent}
      {rank_check}
      if (tensor->device() != ctx.device) return Support::No("tensor/context device mismatch");
      if (!({dtypes})) return Support::No("dtype outside public contract");
    }}'''
    if any("std::string" in a["type"] for a in spec["attributes"]):
        equality_header += "#include <string>\n"
    if any("std::vector<" in a["type"] and "int64_t" not in a["type"] for a in spec["attributes"]):
        equality_header += "#include <vector>\n"
    list_header = ""
    has_placement = any("placement" in t for t in spec["tensors"])
    if has_list or has_placement:
        if has_list:
            list_header = "#include <infini/ops/tensor_list.h>\n"
        checks = []
        for tensor in spec["tensors"]:
            name = tensor["name"]
            if tensor.get("list", False):
                checks.append(f"    for (const auto& tensor : args.{name}) {{ auto support = check_tensor(&tensor); if (!support) return support; }}")
            else:
                pointer = f"(args.{name} ? &*args.{name} : nullptr)" if tensor.get("optional", False) else f"&args.{name}"
                placement = {"host": "false, true", "host_or_execution": "true, true"}.get(tensor.get("placement"))
                flags = ", " + placement if placement else ""
                checks.append(f"    {{ auto support = check_tensor({pointer}{flags}); if (!support) return support; }}")
        placement_args = ", bool on_execution = true, bool on_host = false" if has_placement else ""
        device_check = ("!((on_execution && tensor->device() == ctx.device) || "
                        "(on_host && tensor->device().type() == Device::Type::kCpu))"
                        if has_placement else "tensor->device() != ctx.device")
        validation = f'''    const auto check_tensor = [&ctx](const Tensor* tensor{placement_args}) {{
      if (!tensor) return Support::Yes();
      {rank_check}
      if ({device_check}) return Support::No("tensor/context device mismatch");
      if (!({dtypes})) return Support::No("dtype outside public contract");
      return Support::Yes();
    }};
''' + "\n".join(checks)
    if compact:
        # The original rule provides its own ordered diagnostics.
        devices, validation = "true", ""
    alias = "false" if spec["output_aliasing"] == "disjoint" else "true"
    policy = {"disjoint": "Disjoint", "disjoint_or_exact_input": "ExactInput",
              "overlap_with_input_snapshot": "SnapshotInput"}[spec["output_aliasing"]]
    text = f'''// Generated from {source_name}; do not edit. Contract SHA256: {digest}
#pragma once
#include <infini/ops/provider_sdk.h>
#include <infini/ops/detail/rule_traits.h>
{equality_header}{list_header}{dtype_header}#include <{rule["header"]}>
namespace infini::ops::contracts {{
struct {cls} {{
  inline static constexpr const char* id = {json.dumps(spec["id"])};
  inline static constexpr const char* overload = {json.dumps(spec["overload"])};
  inline static constexpr unsigned version = {spec["version"]};
  inline static constexpr unsigned rule_version = {rule["version"]};
private:
  template<class T> static auto traits_for(T tag) -> decltype({rule["symbol"]}<{rule["version"]}>(tag));
  static ::infini::ops::detail::RuleTraits traits_for(...);
public:
  using RuleTraits = decltype(traits_for(::infini::ops::detail::RuleQuery{{}}));
  static_assert(RuleTraits::accepts(::infini::ops::detail::Aliasing::{policy}),
                "alias policy incompatible with validation rule");
  inline static constexpr bool permits_exact_input_alias = {alias};
  inline static constexpr const char* key = {json.dumps(contract_key(spec))};
  inline static constexpr const char* hash = "{digest}";
  struct Attrs {{
    {fields}
    bool operator==(const Attrs& {rhs}) const {{ return {equals}; }}
  }};
  struct Args {{ {args_fields} }};
  template<class Visitor> static void visit_tensors(const Args& args, Visitor&& visit) {{
    {visit_body}
  }}
  using Metadata = {metadata_type};
  static Metadata metadata(const Args& args) {{ return {{{metadata}}}; }}
  static bool matches_metadata(const Args& args, const Metadata& stored) {{
    return {matches};
  }}
  static Support validate(const Context& ctx, const Args& args,
                          const Attrs& attrs, bool execution) {{
    if (!({devices})) return Support::No("device outside public contract");
{validation}
    return {rule["symbol"]}<{rule["version"]}>(ctx, args, attrs, execution,
                                                     permits_exact_input_alias);
  }}
}};
}} // namespace infini::ops::contracts
{functional_interface(cls, fn, params, names, attr_default=attr_default)}{managed_interface(cls, fn, spec["tensors"], attr_default)}'''
    write_changed(output / f"{fn}.h", text)
    write_changed(output / f"{fn}.contract.json", serialized(spec) + "\n")


def generate(path, output):
    spec = read_contract(path)
    emit(spec, Path(path).name, Path(output))
    return spec


def exported_symbols(name, cls):
    return (f"{cls}Args", f"{cls}Attrs", f"{cls}Plan", name, f"{name}_args",
            f"can_prepare_{name}", f"prepare_{name}", f"prepare_{name}_args")


def current_interface(specs):
    """The declaration owns each spelling, independent of the SDK selection."""
    return "".join(
        f"namespace infini::ops::current {{ using functional::{symbol}; }}\n"
        for spec in sorted(specs, key=contract_key)
        for symbol in exported_symbols(spec["functional_name"], spec["cpp_name"])
    )


def load_catalog(paths):
    specs = [read_contract(path) for path in paths]
    for field, values in (
        ("identity", [contract_key(s) for s in specs]),
        ("C++ name", [s["cpp_name"] for s in specs]),
        ("functional name", [s["functional_name"].lower() for s in specs]),
    ):
        if len(set(values)) != len(values):
            raise ValueError(f"duplicate catalog {field}")
    entrypoints = set()
    for spec in specs:
        name = spec["functional_name"]
        cls = spec["cpp_name"]
        for entrypoint in exported_symbols(name, cls):
            if entrypoint in entrypoints:
                raise ValueError(f"duplicate generated functional entry point: {entrypoint}")
            entrypoints.add(entrypoint)
    return specs


def check_previous_catalog(specs, previous_catalog):
    paths = sorted(previous_catalog.glob("*.contract.json"))
    if not paths:
        raise ValueError(f"previous SDK contract catalog has no installed contracts: {previous_catalog}")
    current = {contract_key(spec): canonical_contract(spec) for spec in specs}
    for spec in load_catalog(paths):
        key = contract_key(spec)
        if key not in current:
            raise ValueError(f"released public contract is missing: {key}")
        if current[key] != canonical_contract(spec):
            raise ValueError(f"released public contract changed: {key}; publish a new version")


def generate_catalog(paths, output, defaults, catalog_source, previous_catalog=None):
    specs = load_catalog(paths)
    if previous_catalog is not None:
        check_previous_catalog(specs, previous_catalog)
    # Resolve deployment choices independently of package discovery order.
    # A package may retain its historical choice as a low-priority fallback.
    policies, devices, fallbacks = {}, {}, {}
    catalog = {contract_key(s): s for s in specs}
    for path in defaults:
        package = read_json(path)
        if (not isinstance(package, dict)
                or set(package) - {"device_defaults", "fallback_device_defaults"} != {"name", "defaults"}
                or not isinstance(package["name"], str)
                or not isinstance(package["defaults"], dict)):
            raise ValueError("unsupported package default policy")
        for key, provider in package["defaults"].items():
            if key in policies:
                raise ValueError("duplicate package default policy")
            if key not in catalog or not isinstance(provider, str) or not provider:
                raise ValueError("default refers to unknown contract or invalid provider")
            policies[key] = provider
        for field, target in (("device_defaults", devices), ("fallback_device_defaults", fallbacks)):
            groups = package.get(field, {})
            if not isinstance(groups, dict):
                raise ValueError(f"invalid {field} policy")
            for device, choices in groups.items():
                if device not in device_names() or not isinstance(choices, dict):
                    raise ValueError(f"invalid {field} device: {device}")
                for key, provider in choices.items():
                    if key not in catalog or not isinstance(provider, str) or not provider:
                        raise ValueError("device default refers to unknown contract or invalid provider")
                    spec = catalog[key]
                    if spec["devices"] != ["any"] and device not in spec["devices"]:
                        raise ValueError(f"device outside default contract domain: {key} on {device}")
                    if (device, key) in target:
                        raise ValueError(f"duplicate {field} for {key} on {device}")
                    if provider.endswith(":{hash}"):
                        provider = provider[:-6] + hashlib.sha256(canonical_contract(spec).encode()).hexdigest()
                    target[device, key] = provider
    # Device policy > global policy > compatibility fallback. Only the
    # last tier is suppressed by a global entry for the same contract.
    for pair, provider in fallbacks.items():
        if pair[1] not in policies:
            devices.setdefault(pair, provider)
    for path, spec in zip(paths, specs):
        emit(spec, Path(path).name, output)
    names = sorted(spec["functional_name"] for spec in specs)
    write_changed(
        output / "all.h",
        "#pragma once\n"
        + "".join(f"#include <infini/ops/contracts/{name}.h>\n" for name in names) + current_interface(specs),
    )
    lines = "\n".join(
        f"  registry.set_default({json.dumps(key)}, {json.dumps(provider)});"
        for key, provider in sorted(policies.items())
    )
    for (device, key), provider in sorted(devices.items()):
        lines += (f"\n  registry.set_default({json.dumps(key)}, Device::Type::{cpp_enum(device)}, "
                  f"{json.dumps(provider)});")
    write_changed(
        catalog_source,
        "#include <infini/ops/provider_sdk.h>\nnamespace infini::ops::sdk {\nINFINIOPS_INTERNAL void apply_assembled_defaults(Registry& registry) {\n  (void)registry;\n"
        + lines
        + "\n}\n}\n",
    )
    manifest = output / ".generated-files.json"
    current = ["all.h"] + [
        f"{name}{suffix}" for name in names for suffix in (".h", ".contract.json")
    ]
    if manifest.exists():
        for old in read_json(manifest):
            if Path(old).name != old:
                raise ValueError("invalid generated manifest path")
            if old not in current:
                (output / old).unlink(missing_ok=True)
    write_changed(manifest, json.dumps(current) + "\n")


def export_index(args):
    if len(args.public_paths) != len(args.contract):
        raise ValueError("public contract paths do not match declarations")
    records = []
    for name, path in zip(args.public_paths, args.contract):
        spec = read_contract(path)
        rule = spec["rule"]
        if isinstance(rule, dict):
            header = rule["header"]
            if header not in args.public_headers and not (args.include_root / header).is_file():
                raise ValueError(f"{name}: missing rule {header}; declare it in PUBLIC_HEADERS")
        records.append(dict(path=name, key=contract_key(spec), version=spec["version"],
                            sha256=hashlib.sha256(canonical_contract(spec).encode()).hexdigest(),
                            header="infini/ops/contracts/" + spec["functional_name"] + ".h",
                            rule=rule))
    surface = {"schema": 1, "contracts": records, "package_headers": args.public_headers,
               "legacy": args.legacy, "lm_compat": args.lm_compat}
    write_changed(args.index, json.dumps(surface, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(fromfile_prefix_chars="@")
    parser.add_argument("--contract", type=Path, nargs="+", required=True)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--output", type=Path)
    destination.add_argument("--compact", action="store_true", help="print one editable contract to stdout")
    parser.add_argument("--defaults", type=Path, nargs="*", default=[])
    parser.add_argument("--catalog-source", type=Path)
    parser.add_argument("--previous-catalog", type=Path,
                        help="installed share/InfiniOps/contracts of the same SDK profile")
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--lm-compat", action="store_true")
    parser.add_argument("--index", type=Path)
    parser.add_argument("--include-root", type=Path)
    parser.add_argument("--public-paths", nargs="+")
    parser.add_argument("--public-headers", nargs="*", default=[])
    args = parser.parse_args()
    if args.compact:
        if (len(args.contract) != 1 or args.index or args.catalog_source or args.previous_catalog
                or args.defaults or args.include_root or args.public_paths or args.public_headers
                or args.legacy or args.lm_compat):
            parser.error("--compact accepts only a single --contract")
        print(json.dumps(compact_contract(read_contract(args.contract[0])), indent=2))
        raise SystemExit(0)
    if args.index:
        export_index(args)
    if args.catalog_source:
        generate_catalog(args.contract, args.output, args.defaults, args.catalog_source,
                         args.previous_catalog)
    elif args.previous_catalog is not None:
        parser.error("--previous-catalog requires --catalog-source")
    elif len(args.contract) == 1:
        generate(args.contract[0], args.output)
    else:
        parser.error("multiple contracts require --catalog-source")
