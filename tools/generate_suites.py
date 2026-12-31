#!/usr/bin/env python3
"""Generate shared calls from independent contract-owned data/goldens."""

import argparse
from functools import lru_cache
import hashlib
import runpy
import json
import math
import re
import struct
from pathlib import Path

from generate_contracts import RULE_DTYPES, attribute_literal, contract_key, load_catalog, read_json, tensor_cpp_type, write_changed

CASES_PER_SOURCE = 64


def _attribute_value(values, field):
    if field["name"] in values:
        return values[field["name"]]
    if "default" not in field:
        raise ValueError("missing required suite attribute: " + field["name"])
    return field["default"]


@lru_cache(maxsize=None)
def _goldens(group):
    if not re.fullmatch(r"[a-z][a-z_0-9]*", group):
        raise ValueError("invalid public fixture generator")
    recipe = Path(__file__).resolve().parents[1] / "suites/generators" / (group + ".py")
    if not recipe.is_file():
        raise ValueError(f"missing public fixture generator: {group}")
    return {name: (json.dumps(suite, indent=2, allow_nan=False) + "\n").encode()
            for name, suite in runpy.run_path(str(recipe))["build_cases"]().items()}


def export_goldens(group):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    for name, raw in _goldens(group).items():
        (output / (name + ".json")).write_bytes(raw)


def read_suite(path):
    data = read_json(path)
    if not isinstance(data, dict) or "generator" not in data:
        return data
    # Only source-tree fixtures can request a recipe. Installed data and
    # external packages stay ordinary JSON with no executable inputs.
    path = Path(path)
    root = Path(__file__).resolve().parents[1] / "suites"
    if (set(data) - {"shared_cases", "session_cases", "oracle", "external_driver"} !=
            {"contract", "component", "generator", "sha256"}
            or data["component"] != PORTABLE_CASES or not isinstance(data["generator"], str)
            or root not in path.resolve().parents):
        raise ValueError("invalid built-in fixture recipe")
    raw = _goldens(data["generator"]).get(path.stem)
    if raw is None or hashlib.sha256(raw).hexdigest() != data["sha256"]:
        raise ValueError(f"public fixture golden digest mismatch: {path}")
    return {**{k: v for k, v in data.items() if k not in ("generator", "sha256")},
            "cases": json.loads(raw)}


# Named IEEE values are input data, never expressions or relaxed output goldens.
_FLOAT32_SPECIAL = {
    "nan": "std::numeric_limits<float>::quiet_NaN()",
    "+inf": "std::numeric_limits<float>::infinity()",
    "-inf": "-std::numeric_limits<float>::infinity()",
}


def numbers(values, *, double_precision=False, allow_ieee=False):
    storage = "float64" if double_precision else "float32-range"
    if not isinstance(values, list):
        raise ValueError(f"suite data must be finite {storage} numbers")

    def literal(value):
        if allow_ieee and not double_precision and isinstance(value, str) and value in _FLOAT32_SPECIAL:
            return _FLOAT32_SPECIAL[value]
        if (type(value) not in (int, float) or not math.isfinite(value)
                or (not double_precision and abs(value) > 3.4028234663852886e38)):
            raise ValueError(f"suite data must be finite {storage} numbers")
        return repr(float(value)) + ("" if double_precision else "f")

    return "{" + ",".join(map(literal, values)) + "}"


def expand_tensor_values(value, *, double_precision=False):
    if isinstance(value, list):
        return value
    if (not isinstance(value, dict) or set(value) != {"count", "fill", "updates"}
        or type(value["count"]) is not int or not 0 <= value["count"] <= 1000000
        or not isinstance(value["updates"], list)):
        raise ValueError("invalid compact tensor-case data")
    numbers([value["fill"]], double_precision=double_precision)
    result = [value["fill"]] * value["count"]
    previous = -1
    for entry in value["updates"]:
        if (not isinstance(entry, list) or len(entry) != 2 or type(entry[0]) is not int
            or not previous < entry[0] < value["count"]):
            raise ValueError("compact tensor-case updates must be ordered, unique and in range")
        numbers([entry[1]], double_precision=double_precision)
        result[entry[0]] = entry[1]
        previous = entry[0]
    return result


def tensor_values(value, *, double_precision=False):
    if isinstance(value, list):
        return numbers(value, double_precision=double_precision, allow_ieee=True)
    expand_tensor_values(value, double_precision=double_precision)

    def literal(number):
        return repr(float(number)) if double_precision else attribute_literal("float", number)

    updates = ", ".join("{" + str(index) + ", " + literal(number) + "}"
                        for index, number in value["updates"])
    helper = "filled_double_values" if double_precision else "filled_values"
    return ("testing::" + helper + "(" + str(value["count"]) + ", "
            + literal(value["fill"]) + ", {" + updates + "})")


INTEGER_WIDTHS = {f"{prefix}{bits}": bits for prefix in ("int", "uint") for bits in (8, 16, 32, 64)}


def integer_tensor_values(value, unsigned=False):
    expand_tensor_values(value)

    def literal(item):
        if unsigned:
            if type(item) is not int or not 0 <= item < (1 << 64):
                raise ValueError("integer fixture requires unsigned uint64 data")
            return f"{item}ULL"
        return attribute_literal("int64_t", item)

    if isinstance(value, list):
        return "{" + ",".join(map(literal, value)) + "}"
    updates = ", ".join("{" + str(index) + ", " + literal(number) + "}"
                        for index, number in value["updates"])
    helper = "integer_values<std::uint64_t>" if unsigned else "integer_values"
    return ("testing::" + helper + "(" + str(value["count"]) + ", "
            + literal(value["fill"]) + ", {" + updates + "})")


def dimensions(values):
    if not isinstance(values, list) or any(
        type(v) is not int or v < 0 or v > 1000000 for v in values
    ):
        raise ValueError(
            "suite dimensions/strides must be bounded nonnegative integers"
        )
    return "{" + ",".join(str(v) for v in values) + "}"


def contiguous_strides(shape):
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return strides


def check_tensor(value, output=False, dtype_domain=None):
    required = {"values", "shape"} | ({"expected"} if output else set())
    if (
        not isinstance(value, dict)
        or not required <= set(value)
        or set(value) - required - ({"strides", "dtype", "atol", "rtol", "storage"} if dtype_domain else {"strides"})
    ):
        raise ValueError("invalid public suite tensor")
    if "rtol" in value and (
        not output or value.get("dtype", "float32") not in ("float16", "bfloat16", "float32", "float64")
    ):
        raise ValueError("relative tolerance requires a floating-point output")
    for field in ("atol", "rtol"):
        tolerance = value.get(field, 0)
        if type(tolerance) not in (int, float) or not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tensor-case tolerance must be finite and nonnegative")
    if dtype_domain and (value.get("dtype", "float32") not in dtype_domain or
                         value.get("dtype", "float32") not in RULE_DTYPES):
        raise ValueError("unsupported shared tensor-case dtype")
    double_precision = bool(dtype_domain and value.get("dtype") == "float64")
    initial = expand_tensor_values(value["values"], double_precision=double_precision) if dtype_domain else value["values"]
    expected = (expand_tensor_values(value["expected"], double_precision=double_precision)
                if dtype_domain else value["expected"]) if output else []
    integer_storage = "storage" in value
    if integer_storage and (value["storage"] != "integer" or value.get("dtype") not in INTEGER_WIDTHS):
        raise ValueError("integer fixture storage requires an integer dtype")
    allow_ieee = bool(dtype_domain and not output and value.get("dtype", "float32") == "float32")
    numbers(initial, double_precision=double_precision, allow_ieee=allow_ieee)
    dimensions(value["shape"])
    strides = value.get("strides", [])
    dimensions(strides)
    if strides and len(strides) != len(value["shape"]):
        raise ValueError("invalid suite strides")
    if not strides:
        strides = contiguous_strides(value["shape"])
    span = (
        0
        if 0 in value["shape"]
        else 1 + sum((d - 1) * s for d, s in zip(value["shape"], strides))
    )
    if span > len(initial):
        raise ValueError("suite allocation is smaller than its strided span")
    if output:
        numbers(expected, double_precision=double_precision)
        if len(expected) != len(initial):
            raise ValueError("golden cardinality mismatch")
    if dtype_domain and value.get("dtype") == "bool":
        if any(item not in (0, 1) for item in initial + expected):
            raise ValueError("boolean tensor-case values must be zero or one")
    if dtype_domain and value.get("dtype") in ("float16", "bfloat16"):
        bound = 65504 if value["dtype"] == "float16" else float.fromhex("0x1.fep127")
        if any(abs(item) > bound for item in initial + expected):
            raise ValueError("reduced floating tensor-case value exceeds finite storage range")
    if dtype_domain and value.get("dtype") in INTEGER_WIDTHS:
        signed = value["dtype"].startswith("int")
        limit = 1 << (INTEGER_WIDTHS[value["dtype"]] - int(signed))
        lower = -limit if signed else 0
        data = initial + expected
        for field in ("values", "expected"):
            if isinstance(value.get(field), dict):
                data.append(value[field]["fill"])
        for item in data:
            if (item != math.trunc(item) or not lower <= item < limit or
                (type(item) is not int if integer_storage else struct.unpack("f", struct.pack("f", item))[0] != item)):
                raise ValueError("integer tensor-case value must be exact in its fixture storage and dtype")


PORTABLE_CASES = {"format": "tensor_cases"}


def check_component(component):
    if component == PORTABLE_CASES:
        return
    if (
        not isinstance(component, dict)
        or set(component) - {"format", "context_setup"} != {"header", "fixture", "runner", "device"}
        or component.get("format", "flat") not in ("flat", "tensor_cases")
        or component["device"] not in ("cpu", "nvidia")
        or not isinstance(component["header"], str)
        or not re.fullmatch(
            r"[A-Za-z_][A-Za-z_0-9]*(?:/[A-Za-z_][A-Za-z_0-9]*)*\.h",
            component["header"],
        )
    ):
        raise ValueError("invalid public suite component")
    fields = ["fixture", "runner"]
    if "context_setup" in component:
        fields.append("context_setup")
    for field in fields:
        if not isinstance(component[field], str) or not re.fullmatch(
            r"[A-Za-z_][A-Za-z_0-9]*(?:::[A-Za-z_][A-Za-z_0-9]*)+", component[field]
        ):
            raise ValueError("invalid public suite component symbol")


def emit_component_case(spec, case, component, *, runner_mode=False):
    if component.get("format") == "tensor_cases":
        return emit_tensor_cases(spec, case, component, runner_mode=runner_mode)
    names = [t["name"] for t in spec["tensors"]]
    access = [t["access"] for t in spec["tensors"]]
    if not access or access[-1] not in ("write", "readwrite") or any(
        mode not in ("read", "readwrite") for mode in access[:-1]
    ):
        raise ValueError("suite component v1 requires one output after its inputs")
    tensors = [case[n] if case[n] is not None else {"values": [], "shape": [], "strides": []} for n in names]
    out = tensors[-1]
    parts = [numbers(t["values"]) for t in tensors] + [numbers(out["expected"])]
    parts += [dimensions(t["shape"]) for t in tensors]
    parts += [dimensions(t.get("strides", [])) for t in tensors]
    parts += ["true" if case[t["name"]] is not None else "false"
              for t in spec["tensors"] if t.get("optional", False)]
    attrs = [
        _attribute_value(case["attributes"], a) for a in spec["attributes"]
    ]
    values = ",".join(
        attribute_literal(a["type"], v)
        for v, a in zip(attrs, spec["attributes"])
    )
    arguments = ", ".join(
        [tensor_cpp_type(t) + " " + t["name"] for t in spec["tensors"][:-1]]
        + [a["type"] + " " + a["name"] for a in spec["attributes"]]
        + [f"Tensor {names[-1]}"]
    )
    cls, fn = spec["cpp_name"], spec["functional_name"]
    setup = component["context_setup"] + "(ctx);" if "context_setup" in component else ""
    invocation = ", ".join(names)
    attr_names = ",".join(a["name"] for a in spec["attributes"])
    fixture = component["fixture"] + "{" + ",".join(parts) + "}"
    call_args = fixture + (", " + values if values else "")
    device = {"cpu": "kCpu", "nvidia": "kNvidia"}[component["device"]]
    if runner_mode:
        return f"""{component["runner"]}({call_args},
          [&]( {arguments}) {{
            testing::run_contract_case<contracts::{cls}>(registry, session, options, {{{invocation}}}, {{{attr_names}}},
              [&](const Context& ctx) {{ functional::{fn}(ctx, {invocation}, {{{attr_names}}}); }});
          }});"""
    body = f"""    {{
      const auto providers = registry.provider_ids<contracts::{cls}>(Device::Type::{device});
      if (providers.empty()) throw std::runtime_error("declared {component["device"]} suite has no provider");
      for (const auto& provider : providers) {{
        {component["runner"]}({call_args},
          [&]( {arguments}) {{
            Context ctx({names[-1]}.device());
            {setup}
            auto plan = registry.prepare<contracts::{cls}>(ctx, {{{invocation}}}, {{{attr_names}}}, Policy{{provider}});
            plan.call(ctx, {{{invocation}}});
          }});
      }}
      {component["runner"]}({call_args},
        [&]( {arguments}) {{
          Context ctx({names[-1]}.device());
          {setup}
          functional::{fn}(ctx, {invocation}, {{{attr_names}}});
        }});
    }}"""
    return body


def check_case_options(spec, case):
    if any(t["name"] in ("expect_reject", "views") for t in spec["tensors"]):
        raise ValueError("portable case metadata conflicts with a tensor name")
    if "expect_reject" in case and case["expect_reject"] != "contract":
        raise ValueError("shared rejection cases must reject at the contract boundary")
    views = case.get("views", {})
    names = [t["name"] for t in spec["tensors"]]
    if not isinstance(views, dict) or (views and any(t.get("list") for t in spec["tensors"])):
        raise ValueError("views need named individual tensors")
    if views and not case.get("expect_reject"):
        raise ValueError("shared views are supported only for contract rejection")
    for child, parent in views.items():
        if (child not in names or parent not in names or names.index(parent) >= names.index(child)
                or parent in views or not isinstance(case.get(child), dict)
                or not isinstance(case.get(parent), dict)):
            raise ValueError("view must refer to an earlier allocated tensor")
        a, b = case[child], case[parent]
        if ("placement" in a or "placement" in b or
                any(a.get(k, default) != b.get(k, default) for k, default in (
                    ("dtype", "float32"), ("storage", None), ("values", None)))):
            raise ValueError("shared views must agree on initial storage")


def emit_tensor_cases(spec, case, component, *, device_type=None, context=None, runner_mode=False, portable=False):
    entries, bindings = [], []
    offset = 0
    for index, tensor in enumerate(spec["tensors"]):
        # Contract names such as "values" may also name runner parameters.
        name = f"binding_{index}"
        value = case[tensor["name"]]
        values = value if tensor.get("list", False) else [value]
        for entry in values:
            if entry is None:
                entries.append("testing::TensorCase{{}, {}, {}, {}, false}")
            else:
                expected = entry["expected"] if tensor["access"] != "read" else entry["values"]
                # A read-only tensor must retain its actual storage values.
                # Conversion to FP16/BF16 happens before execution. Never
                # round an output oracle or change the suite tolerance here.
                if tensor["access"] == "read" and entry.get("dtype") in ("float16", "bfloat16"):
                    from dtype_variants import storage_values
                    expected = storage_values(expected, entry["dtype"])
                double_precision = entry.get("dtype") == "float64"
                typed_storage = "storage" in entry or double_precision
                fields = [
                    "{}" if typed_storage else tensor_values(entry["values"]),
                    "{}" if typed_storage else tensor_values(expected),
                    dimensions(entry["shape"]), dimensions(entry.get("strides", [])),
                    "true", "testing::boolean_case_dtype()" if runner_mode and entry.get("dtype") == "bool" else "DataType::" + RULE_DTYPES[entry.get("dtype", "float32")],
                    attribute_literal("float", entry.get("atol", 1e-6)),
                ]
                host = "true" if entry.get("placement") == "host" else "false"
                if double_precision:
                    fields += ["{}", "{}", host, tensor_values(entry["values"], double_precision=True),
                               tensor_values(expected, double_precision=True)]
                elif "storage" in entry and entry["dtype"].startswith("uint"):
                    fields += ["{}", "{}", host, "{}", "{}", integer_tensor_values(entry["values"], True),
                               integer_tensor_values(expected, True)]
                elif "storage" in entry:
                    fields += [integer_tensor_values(entry["values"]), integer_tensor_values(expected), host]
                elif host == "true":
                    fields += ["{}", "{}", host]
                if "rtol" in entry:
                    if not double_precision:
                        fields = fields[:7] + ["{}", "{}", host, "{}", "{}"]
                    fields += ["{}", "{}", attribute_literal("float", entry["rtol"])]
                entries.append("testing::TensorCase{" + ", ".join(fields) + "}")
        if tensor.get("list", False):
            bindings.append(f"std::vector<Tensor> {name}; {name}.reserve({len(values)});")
            for i in range(len(values)):
                bindings.append(f"{name}.emplace_back(values.at({offset + i}).value());")
        else:
            expression = f"values.at({offset})"
            if not tensor.get("optional", False):
                expression += ".value()"
            bindings.append(f"const auto& {name} = {expression};")
        offset += len(values)
    attrs = spec["attributes"]
    attr_values = ", ".join(attribute_literal(a["type"], _attribute_value(case["attributes"], a))
                            for a in attrs)
    fixture = ("testing::TensorCases" if runner_mode else component["fixture"]) + "{" + ", ".join(entries) + "}"
    tensors = ", ".join(f"binding_{i}" for i in range(len(spec["tensors"])))
    invocation = spec.get("invocation", [])
    live_values = [attribute_literal(field["type"], case.get("invocation", {}).get(field["name"], field["default"]))
                   for field in invocation]
    arguments = ", ".join([tensors, *live_values])
    cls, fn = spec["cpp_name"], spec["functional_name"]
    call_default = (f"functional::{fn}_args(ctx, {{{arguments}}}, attrs);" if invocation
                    else f"functional::{fn}(ctx, {tensors}, attrs);")
    if runner_mode:
        view_arg = ""
        if portable and case.get("views"):
            names = [t["name"] for t in spec["tensors"]]
            pairs = ["{%d,%d}" % (names.index(child), names.index(parent))
                     for child, parent in case["views"].items()]
            view_arg = ", {" + ", ".join(pairs) + "}"
        rejection = "true" if portable and case.get("expect_reject") else "false"
        return f"""session.run({fixture}, contracts::{cls}::Attrs{{{attr_values}}},
          [&](const std::vector<std::optional<Tensor>>& values, const contracts::{cls}::Attrs& attrs) {{
            {" ".join(bindings)}
            testing::run_contract_case<contracts::{cls}>(registry, session, options, {{{arguments}}}, attrs,
              [&](const Context& ctx) {{ {call_default} }}, {rejection});
          }}{view_arg});"""
    device = device_type or {"cpu": "kCpu", "nvidia": "kNvidia"}[component["device"]]
    setup = component["context_setup"] + "(ctx);" if "context_setup" in component else ""
    call = fixture + f", contracts::{cls}::Attrs{{{attr_values}}}"
    context_device = context or (f"Device(Device::Type::{device}, 0)" if (
        spec["tensors"][0].get("optional", False) or any(
            t.get("list", False) or "placement" in t for t in spec["tensors"]))
        else "values.front().value().device()")
    return f"""    {{
      const auto providers = registry.provider_ids<contracts::{cls}>(Device::Type::{device});
      if (providers.empty()) throw std::runtime_error("declared {component["device"]} suite has no provider");
      for (std::size_t i = 0; i <= providers.size(); ++i) {{
        {component["runner"]}({call},
          [&](const std::vector<std::optional<Tensor>>& values, const contracts::{cls}::Attrs& attrs) {{
            {" ".join(bindings)}
            Context ctx({context_device});
            {setup}
            if (i < providers.size()) {{
              auto plan = registry.prepare<contracts::{cls}>(ctx, {{{arguments}}}, attrs, Policy{{providers[i]}});
              plan.call(ctx, {{{arguments}}});
            }} else {{
              {call_default}
            }}
          }});
      }}
    }}"""


def emit_suite_sources(directory, cpu_cases, nvidia_cases):
    written = set()
    function_names = {"cpu": [], "nvidia": []}
    for device, cases in (("cpu", cpu_cases), ("nvidia", nvidia_cases)):
        for start in range(0, len(cases), CASES_PER_SOURCE):
            chunk = cases[start:start + CASES_PER_SOURCE]
            name = f"infiniops_public_suite_{device}_{start // CASES_PER_SOURCE}"
            source = directory / f"{name}.cc"
            headers = {header for includes, _ in chunk for header in includes}
            body = (
                "".join(f"#include <{header}>\n" for header in sorted(headers))
                + f"\nvoid {name}(const infini::ops::sdk::Registry& registry) {{\n"
                + "  using namespace infini::ops;\n"
                + "\n".join(code for _, code in chunk) + "\n}\n"
            )
            if device == "nvidia":
                body = "#ifdef INFINIOPS_PUBLIC_SUITE_NVIDIA\n" + body + "#endif\n"
            write_changed(source, body)
            written.add(source)
            function_names[device].append(name)
    for obsolete in set(directory.glob("infiniops_public_suite_*.cc")) - written:
        obsolete.unlink()
    return function_names["cpu"], function_names["nvidia"]


def generate(contracts, suites, output, suite_output_dir=None, chunk_dir=None,
             nvidia_count_output=None, runner_output_dir=None, tensor_output_dir=None):
    specs = {contract_key(s): s for s in load_catalog(contracts)}
    covered = set()
    emitted = []
    nvidia_emitted = []
    seen = set()
    count = 0
    nvidia_count = 0
    merged = {}
    rejected_dtypes = {}
    session_cases = {}
    shared_cases = {}
    components = {}
    oracles = {}
    external_drivers = {}
    headers = set()
    nvidia_headers = set()
    for path in suites:
        suite = read_suite(path)
        if (
            not isinstance(suite, dict)
            or not {"contract", "cases"} <= set(suite)
            or set(suite) - {"contract", "cases", "component", "oracle", "external_driver",
                             "session_cases", "shared_cases", "rejected_dtypes"}
        ):
            raise ValueError("invalid public suite fields")
        key = suite["contract"]
        if key not in specs:
            raise ValueError("suite references unknown contract")
        if not isinstance(suite["cases"], list) or not suite["cases"]:
            raise ValueError("empty public suite")
        spec = specs[key]
        component = suite.get("component")
        oracle = suite.get("oracle")
        if "oracle" in suite:
            if component != PORTABLE_CASES or oracle in (None, PORTABLE_CASES) or "external_driver" in suite:
                raise ValueError("a supplementary oracle requires tensor_cases and its own runner")
            check_component(oracle)
        if key in components and oracles.get(key) != oracle:
            raise ValueError("conflicting supplementary oracles")
        if oracle is not None:
            oracles[key] = oracle
        external_driver = suite.get("external_driver")
        if "external_driver" in suite and (
            ("component" in suite and component != PORTABLE_CASES)
            or not isinstance(external_driver, str)
            or not re.fullmatch(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+", external_driver)
        ):
            raise ValueError("invalid external public suite driver")
        portable = component == PORTABLE_CASES
        if component is not None:
            check_component(component)
        # An SDK exclusion belongs only to mandatory rejection fixtures.
        # It must never widen a positive case or the generated contract guard.
        rejected = suite.get("rejected_dtypes", [])
        if "rejected_dtypes" in suite and (
            not portable or not isinstance(rejected, list) or not rejected
            or any(not isinstance(dt, str) or dt not in RULE_DTYPES or dt in spec["dtypes"] for dt in rejected)
            or len(set(rejected)) != len(rejected)
        ):
            raise ValueError("invalid rejected dtype domain")
        untested = set(rejected)
        # A mandatory tensor fixture uses the standard adapter even when the
        # historical component has its own storage or reference generator.
        shared = suite.get("shared_cases", [])
        if "shared_cases" in suite:
            if not isinstance(shared, list) or not shared or not all(isinstance(c, dict) for c in shared):
                raise ValueError("shared_cases requires tensor fixtures")
            shared_cases.setdefault(key, []).extend(shared)
        extra = suite.get("session_cases", [])
        if "session_cases" in suite:
            if (not portable or not isinstance(extra, list) or not extra or not all(isinstance(c, dict) for c in extra)):
                raise ValueError("session_cases requires tensor_cases")
            session_cases.setdefault(key, []).extend(extra)
        standalone = oracle if portable else component
        if standalone is not None:
            (nvidia_headers if standalone["device"] == "nvidia" else headers).add(standalone["header"])
        if key in components and (components[key] != component or
                                  external_drivers.get(key) != external_driver):
            raise ValueError("conflicting suite components for one contract")
        components[key] = component
        if external_driver is not None:
            external_drivers[key] = external_driver
        invocation = spec.get("invocation", [])
        uses_tensor_cases = external_driver is not None or (
            component is not None and component.get("format") == "tensor_cases")
        if invocation and not uses_tensor_cases:
            raise ValueError("invocation scalar suites require tensor_cases")
        covered.add(key)
        merged.setdefault(key, []).extend(suite["cases"])
        # Domain-specific fixtures use the session adapter, including for flat suites.
        for index_in_suite, case in enumerate(suite["cases"] + extra + shared):
            portable = component == PORTABLE_CASES or index_in_suite >= len(suite["cases"])
            tensor_cases = uses_tensor_cases or portable
            tensor_names = [t["name"] for t in spec["tensors"]]
            optional_fields = {"invocation"} if invocation else set()
            if portable:
                optional_fields.update(("expect_reject", "views"))
                check_case_options(spec, case)
            if set(case) - optional_fields != {"name", "attributes", *tensor_names} or not isinstance(
                case["name"], str
            ):
                raise ValueError("invalid public case fields")
            if (key, case["name"]) in seen:
                raise ValueError("duplicate public case")
            seen.add((key, case["name"]))
            live_values = case.get("invocation", {})
            if not isinstance(live_values, dict) or set(live_values) - {field["name"] for field in invocation}:
                raise ValueError("unknown suite invocation scalar")
            for field in invocation:
                attribute_literal(field["type"], live_values.get(field["name"], field["default"]))
            dtype_domain = spec["dtypes"] if tensor_cases else None
            probe = rejected and index_in_suite < len(suite["cases"]) and case.get("expect_reject") == "contract"
            if probe:
                dtype_domain = spec["dtypes"] + rejected
            for index, tensor in enumerate(spec["tensors"]):
                if case[tensor["name"]] is None and tensor.get("optional", False):
                    continue
                writes = tensor["access"] == "write" or (
                    tensor["access"] == "readwrite" and (
                        tensor_cases or (component is not None and index == len(tensor_names) - 1)
                    )
                )
                if tensor.get("list", False):
                    if dtype_domain is None or not isinstance(case[tensor["name"]], list):
                        raise ValueError("tensor lists require tensor_cases with an array of tensor data")
                    for entry in case[tensor["name"]]:
                        check_tensor(entry, writes, dtype_domain)
                        if probe:
                            untested.discard(entry.get("dtype", "float32"))
                else:
                    entry = case[tensor["name"]]
                    if isinstance(entry, dict) and "placement" in entry:
                        if (not tensor_cases or (component is not None and not portable and component["device"] != "nvidia") or writes
                            or tensor.get("placement") not in ("host", "host_or_execution")
                            or entry["placement"] != "host"):
                            raise ValueError("invalid host suite tensor placement")
                        entry = {k: v for k, v in entry.items() if k != "placement"}
                    elif (tensor.get("placement") == "host" and external_driver is None
                          and component is not None and (portable or component["device"] != "cpu")):
                        raise ValueError("suite must explicitly place host control tensors")
                    check_tensor(entry, writes, dtype_domain)
                    if probe:
                        untested.discard(entry.get("dtype", "float32"))
            attrs = case["attributes"]
            if not isinstance(attrs, dict) or set(attrs) - {
                a["name"] for a in spec["attributes"]
            }:
                raise ValueError("unknown suite attribute")
            attr_values = [
                _attribute_value(attrs, a) for a in spec["attributes"]
            ]
            for attribute, value in zip(spec["attributes"], attr_values):
                attribute_literal(attribute["type"], value)
            if (external_driver is not None or index_in_suite >= len(suite["cases"])
                    or (portable and not standalone)):
                continue
            if standalone is not None:
                nvidia_count += standalone["device"] == "nvidia"
                if output is None:
                    continue
                target = nvidia_emitted if standalone["device"] == "nvidia" else emitted
                target.append((
                    (f"infini/ops/contracts/{spec['functional_name']}.h", standalone["header"]),
                    emit_component_case(spec, case, standalone),
                ))
                count += 1
                continue
            raise ValueError("an explicit tensor_cases component is required")
        if untested:
            raise ValueError(f"missing mandatory dtype rejection probes: {sorted(untested)}")
        if rejected:
            rejected_dtypes.setdefault(key, set()).update(rejected)
    if covered != set(specs):
        raise ValueError("every selected contract requires a nonempty public suite")
    if tensor_output_dir:
        # The session export contains only data. Supplementary checks can
        # be installed separately without changing the case definitions.
        names = []
        for key, cases in merged.items():
            if components[key] != PORTABLE_CASES:
                continue
            canonical = dict(contract=key, cases=cases, component=PORTABLE_CASES)
            if key in rejected_dtypes:
                canonical["rejected_dtypes"] = sorted(rejected_dtypes[key])
            for field, group in (("shared_cases", shared_cases), ("session_cases", session_cases)):
                if key in group:
                    canonical[field] = group[key]
            name = specs[key]["functional_name"] + ".json"
            names.append(name)
            write_changed(tensor_output_dir / name, json.dumps(canonical, indent=2, sort_keys=True) + "\n")
        manifest = tensor_output_dir / ".generated-files.json"
        if manifest.exists():
            for old in read_json(manifest):
                if Path(old).name != old or not old.endswith(".json"):
                    raise ValueError("invalid tensor suite manifest")
                if old not in names:
                    (tensor_output_dir / old).unlink(missing_ok=True)
        write_changed(manifest, json.dumps(names) + "\n")
    if suite_output_dir:
        current = []
        for key, cases in merged.items():
            name = specs[key]["functional_name"] + ".json"
            current.append(name)
            write_changed(
                suite_output_dir / name,
                json.dumps(
                    {
                        "contract": key,
                        "cases": cases,
                        **({"rejected_dtypes": sorted(rejected_dtypes[key])} if key in rejected_dtypes else {}),
                        **({"shared_cases": shared_cases[key]} if key in shared_cases else {}),
                        **({"session_cases": session_cases[key]} if key in session_cases else {}),
                        **({"oracle": oracles[key]} if key in oracles else {}),
                        **({"external_driver": external_drivers[key]} if key in external_drivers else {}),
                        **(
                            {"component": components[key]}
                            if components[key] is not None
                            else {}
                        ),
                    },
                    sort_keys=True,
                    indent=2,
                )
                + "\n",
            )
        manifest = suite_output_dir / ".generated-files.json"
        if manifest.exists():
            for old in read_json(manifest):
                if Path(old).name != old:
                    raise ValueError("invalid suite generation manifest")
                if old not in current:
                    (suite_output_dir / old).unlink(missing_ok=True)
        write_changed(manifest, json.dumps(current) + "\n")
    if runner_output_dir is not None:
        from runner_codegen import emit_runner_sources
        emit_runner_sources(runner_output_dir, specs, merged, components, external_drivers,
                            emit_tensor_cases, session_cases, shared_cases, oracles)
    nvidia_contracts = sum(
        (oracles.get(key) or component or {}).get("device") == "nvidia"
        for key, component in components.items()
    )
    if nvidia_count_output is not None:
        write_changed(nvidia_count_output, f"{nvidia_count}\n")
    if output is None:
        return
    portable_count = sum(c == PORTABLE_CASES and key not in external_drivers and key not in oracles
                         for key, c in components.items())
    generated_contracts = len(covered) - len(external_drivers) - portable_count
    external_summary = (f" external_suites_not_run={len(external_drivers)}" if external_drivers else "")
    if portable_count:
        external_summary += f" session_suites_not_run={portable_count}"
    main = "int main() {\n"
    cpu_summary = f'    std::cout << "PASS public_suites={generated_contracts} cases={count}{external_summary}\\n";\n'
    gpu_body = ""
    declarations = ""
    common_headers = "#include <infini/ops/functional.h>\n#include <infini/ops/testing/binary_suite.h>\n"
    cpu_body = "\n".join(code for _, code in emitted)
    nvidia_body = "\n".join(code for _, code in nvidia_emitted)
    if chunk_dir is not None:
        use_chunks = count > CASES_PER_SOURCE
        cpu_names, nvidia_names = emit_suite_sources(
            chunk_dir, emitted if use_chunks else [], nvidia_emitted if use_chunks else [])
        if use_chunks:
            common_headers = "#include <infini/ops/provider_sdk.h>\n"
            headers.clear()
            nvidia_headers.clear()
            cpu_body = "\n".join(f"    {name}(registry);" for name in cpu_names)
            nvidia_body = "\n".join(f"      {name}(registry);" for name in nvidia_names)
            declarations = "".join(f"void {name}(const infini::ops::sdk::Registry&);\n" for name in cpu_names)
            if nvidia_names:
                declarations += "#ifdef INFINIOPS_PUBLIC_SUITE_NVIDIA\n" + "".join(
                    f"void {name}(const infini::ops::sdk::Registry&);\n" for name in nvidia_names
                ) + "#endif\n"
    if nvidia_count:
        main = (
            "int main(int argc, char** argv) {\n"
            "#ifdef INFINIOPS_PUBLIC_SUITE_NVIDIA\n"
            '  const bool run_nvidia = argc == 2 && std::string_view(argv[1]) == "--nvidia";\n'
            "  if (argc != 1 && !run_nvidia) return 2;\n"
            "#else\n"
            "  if (argc != 1) return 2;\n"
            "#endif\n"
        )
        cpu_summary = (
            f'    std::cout << "PASS public_suites={generated_contracts - nvidia_contracts}'
            f' cases={count - nvidia_count} nvidia_cases_not_run={nvidia_count}{external_summary}\\n";\n'
        )
        gpu_body = (
            "#ifdef INFINIOPS_PUBLIC_SUITE_NVIDIA\n"
            "    if (run_nvidia) {\n" + nvidia_body + "\n"
            + f'    std::cout << "PASS nvidia_public_suites={nvidia_contracts} cases={nvidia_count}{external_summary}\\n";\n'
            "    return 0;\n    }\n"
            + "#endif\n"
        )
    write_changed(
        output,
        common_headers
        + "".join(f"#include <{header}>\n" for header in sorted(headers))
        + (
            "#ifdef INFINIOPS_PUBLIC_SUITE_NVIDIA\n"
            + "".join(f"#include <{header}>\n" for header in sorted(nvidia_headers - headers))
            + "#endif\n"
            if nvidia_headers else ""
        )
        + "#include <iostream>\n#include <string_view>\n"
        + declarations
        + main
        + "  try {\n    using namespace infini::ops;\n    const auto& registry=sdk::global_registry();\n"
        + gpu_body
        + cpu_body
        + "\n" + cpu_summary
        + '    return 0;\n  } catch(const std::exception& error) { std::cerr << error.what() << "\\n"; return 1; }\n}\n',
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(fromfile_prefix_chars="@")
    parser.add_argument("--contracts", type=Path, nargs="+", required=True)
    parser.add_argument("--suites", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--suite-output-dir", type=Path)
    parser.add_argument("--tensor-output-dir", type=Path)
    parser.add_argument("--chunk-dir", type=Path)
    parser.add_argument("--nvidia-count-output", type=Path)
    parser.add_argument("--runner-output-dir", type=Path)
    args = parser.parse_args()
    if args.output is None and (args.runner_output_dir is None or args.chunk_dir is not None):
        parser.error("--output is required unless generating only a runner")
    generate(args.contracts, args.suites, args.output, args.suite_output_dir,
             args.chunk_dir, args.nvidia_count_output, args.runner_output_dir, args.tensor_output_dir)
