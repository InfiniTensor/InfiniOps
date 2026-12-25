"""Compile opt-in legacy signatures directly onto installed typed contracts."""

import json
import re


def emit(paths, catalog, signatures, unique, included, fragments, bridges):
    contracts = {}
    for spec in catalog:
        contracts.setdefault(spec["id"], []).append(spec)
    seen = set()
    for path in paths:
        op = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
        cls = op["class"]
        if not re.fullmatch(r"(?:[a-z_]\w*::)?[A-Z]\w*", cls) or cls in seen:
            raise ValueError(f"invalid or duplicate public class in {path}")
        seen.add(cls)
        name = path.stem
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or f"compat_{name}.cc" in bridges:
            raise ValueError(f"duplicate legacy entry: {path}")
        fields, = signatures(f"void operator()({op['signature']}) const;")
        by_name = {f["name"]: f["type"] for f in fields}
        if len(by_name) != len(fields) or fields[0]["type"] != "Tensor":
            raise ValueError(f"invalid signature in {path}")
        ns, _, public = cls.rpartition("::")
        fullname = "infini::ops" + ("::" + ns if ns else "")
        # Only the ABI signature is imported. Providers own all computation.
        signature = ", ".join(f"{t} {k}" for k, t in by_name.items())
        included.append(f"namespace {fullname} {{ class {public} : public Operator<{public}> {{\n"
                        f"public: virtual void operator()({signature}) const = 0;\n}}; }}")
        params = ", ".join(f"const {t}& {k}" for k, t in by_name.items())
        values = ", ".join(by_name)
        typed = not op.get("declaration_only", False)
        projection = header = ""
        if typed:
            spec, = [s for s in contracts.get(op["contract"], [])
                     if s["version"] == op.get("version", 1) and
                     s["overload"] == op.get("overload", s["overload"])]
            projection = projector(cls, spec, op, by_name)
            header = (f'#include <infini/ops/contracts/{spec["functional_name"]}.h>\n'
                      '#include <infini/ops/compat/typed_route.h>\n')
        owner = f"std::unique_ptr<Operator<{cls}>>"
        no = 'throw std::invalid_argument("declaration has no provider");'
        declarations = []
        definitions = []
        for method, ret, pre, code in [
            ("indices", "std::vector<std::size_t>", "const Device::Type& device", "return Route::indices(device);"),
            ("make", owner, "const Config& config, ", "return Route::make(config, values);"),
            ("can", "bool", "const Config& config, ", "return Route::can(config, values);"),
            ("call", "void", "const Handle& handle, const Config& config, ", "Route::call(handle, config, values);"),
            ("invoke", "void", f"const Operator<{cls}>& op, const Handle&, ", "Route::invoke(op, values);"),
            ("make_default", owner, "", f"return make(Config{{}}, {values});"),
            ("call_default", "void", "", f"call(Handle{{}}, Config{{}}, {values});"),
        ]:
            formals = pre if method == "indices" else pre + params
            declarations.append(f"  static INFINIOPS_API {ret} {method}({formals});")
            if not typed:
                code = {"indices": "return {};", "can": "return false;"}.get(method, no)
            elif method in ("make", "can", "call", "invoke"):
                code = "auto values = std::tie(" + values + "); " + code
            definitions.append(f"{ret} Binding<{cls}>::{method}({formals}) {{ {code} }}")
        fragments.append(f"""template<> INFINIOPS_API std::atomic<std::size_t> CacheEpoch<{cls}>::value;
template<> struct Binding<{cls}> {{
{chr(10).join(declarations)}
  static Config default_config(const Device::Type& device) {{
    if (indices(device).empty()) throw std::invalid_argument("no active implementation");
    return Config::ProductDefault(0);
  }}
}};""")
        bridges[f"compat_{name}.cc"] = f"""#include <infini/ops/compat/generated.h>
{header}namespace infini::ops::compat {{
template<> INFINIOPS_API std::atomic<std::size_t> CacheEpoch<{cls}>::value{{0}};
{projection}
{chr(10).join(definitions)}
}}
"""


def projector(cls, spec, op, fields):
    tensors = op["arguments"]
    attrs = op["attributes"]
    config = op.get("config_attributes", {})
    constants = {k: v for k, v in attrs.items() if type(v) is int}
    if (set(tensors) != {x["name"] for x in spec["tensors"]} or
            set(attrs).intersection(config) or
            set(attrs).union(config) != {x["name"] for x in spec["attributes"]} or
            (set(tensors.values()).union(v for k, v in attrs.items() if k not in constants) - {None}) != set(fields)):
        raise ValueError(f"incomplete typed projection for {cls}")
    expr = {k: f"std::get<{i}>(v)" for i, k in enumerate(fields)}
    args = []
    for field in spec["tensors"]:
        arg = tensors[field["name"]]
        if arg is None and not field.get("optional"):
            raise ValueError(f"missing required tensor for {cls}")
        args.append(expr[arg] if arg is not None else "std::nullopt")
    initializers, cache = [], []
    consumers = set()
    for field in spec["attributes"]:
        key = field["name"]
        if key in constants:
            n = constants[key]
            if field["type"] != "int64_t" or not -(1 << 63) < n < (1 << 63):
                raise ValueError(f"invalid fixed attribute for {cls}.{key}")
            value = f"int64_t{{{n}}}"
        elif key in config:
            if not re.fullmatch(r"\w+::\w+", config[key]):
                raise ValueError(f"invalid configuration accessor for {cls}")
            consumers.add(config[key].split("::")[0])
            value = f"{config[key]}(cfg)"
        else:
            ref = attrs[key]
            if ref is None:
                if "default" not in field:
                    raise ValueError(f"no contract default for {cls}.{key}")
                initializers.append(f"Contract::Attrs{{}}.{key}")
                cache.append("a." + key)
                continue
            value = expr[ref]
            if fields[ref] == "size_t" and field["type"] == "int64_t":
                value = f"checked_signed_size({value})"
            elif fields[ref] != field["type"]:
                raise ValueError(f"unqualified attribute conversion for {cls}.{key}")
        initializers.append(value)
        cache.append("a." + key)
    if len(consumers) > 1:
        raise ValueError(f"ambiguous configuration type for {cls}")
    unsupported = "cfg.requires_config_aware_provider()"
    if consumers:
        unsupported += f" && typeid(cfg) != typeid({consumers.pop()})"
    return f"""template<> struct ExecutionFamily<{cls}> {{
  using Contract = contracts::{spec['cpp_name']};
  using InvocationState = compat::InvocationState;
  using Args = std::tuple<{', '.join('const ' + t + '&' for t in fields.values())}>;
  static Contract::Args project(const Args& v) {{ return {{{', '.join(args)}}}; }}
  static Contract::Attrs attrs(const Args& v, const Config& cfg) {{
    (void)v;
    if ({unsupported})
      throw sdk::LegacySelectionError("unsupported configuration for {cls}");
    return {{{', '.join(initializers)}}};
  }}
  static auto key(const Contract::Attrs& a) {{ (void)a; return std::make_tuple({', '.join(cache)}); }}
}};
using Route = TypedRoute<{cls}>;"""
