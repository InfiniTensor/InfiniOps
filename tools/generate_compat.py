#!/usr/bin/env python3
"""Import fixed public C++ declarations into the single Registry/Plan ABI.

This importer deliberately accepts a bounded C++ declaration grammar. It fails
closed on signatures it cannot represent. The frozen base header is the sole
declaration input; generated tuples and compatibility overloads are not edited.
Kernel metadata bodies remain source, but old CacheKeyBuilder specializations
are removed: they are never part of new dispatch or caching.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re


def write_changed(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8", newline="\n")


def write_bridges(output, bridges):
    """Keep implementation TUs beside include/, outside the installed headers."""
    directory = output.parent / "src"
    directory.mkdir(parents=True, exist_ok=True)
    ownership = directory / ".compat-generated-sources.json"
    if ownership.exists():
        for name in json.loads(ownership.read_text(encoding="utf-8")):
            if not re.fullmatch(r"compat_[a-z][a-z0-9_]*\.cc", name):
                raise ValueError("invalid compatibility source ownership record")
            if name not in bridges:
                (directory / name).unlink(missing_ok=True)
    for name, text in bridges.items():
        write_changed(directory / name, text)
    write_changed(ownership, json.dumps(sorted(bridges)) + "\n")
    write_changed(
        output.parent / "sources.cmake",
        "set(INFINIOPS_LM_COMPAT_BRIDGE_SOURCES\n"
        + "".join(
            f'  "${{CMAKE_CURRENT_LIST_DIR}}/src/{name}"\n' for name in sorted(bridges)
        )
        + ")\n",
    )


SUPPORTED_TYPES = {
    "Tensor",
    "bool",
    "double",
    "float",
    "int",
    "int64_t",
    "size_t",
    "std::optional<DataType>",
    "std::optional<Tensor>",
    "std::optional<double>",
    "std::optional<float>",
    "std::optional<int64_t>",
    "std::optional<int>",
    "std::optional<std::vector<int64_t>>",
    "std::string",
    "std::vector<Tensor>",
    "std::vector<int64_t>",
}


def split_parameters(text):
    result, start, depth = [], 0, 0
    for i, char in enumerate(text):
        if char in "<([{":
            depth += 1
        elif char in ">)]}":
            depth -= 1
        elif char == "," and depth == 0:
            result.append(text[start:i].strip())
            start = i + 1
    result.append(text[start:].strip())
    return result


def strip_comments(text):
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)


def signatures(text):
    clean = strip_comments(strip_cache_builders(text))
    declarations = re.findall(
        r"\b(?!return\b)([A-Za-z_][A-Za-z_0-9:<>, \t*&]*)\s+operator\s*\(\s*\)\s*\(",
        clean,
    )
    for result_type in declarations:
        words = [
            w
            for w in result_type.split()
            if w not in ("virtual", "inline", "static", "constexpr")
        ]
        if words != ["void"]:
            raise ValueError(
                "non-void operator() requires an explicit supported return contract"
            )
    result, seen = [], set()
    matches = list(
        re.finditer(r"\bvoid\s+operator\s*\(\s*\)\s*\((.*?)\)\s*const", clean, re.S)
    )
    if len(matches) != len(re.findall(r"\bvoid\s+operator\s*\(\s*\)", clean)):
        raise ValueError("unsupported public operator declaration grammar")
    for match in matches:
        args = []
        for param in split_parameters(match.group(1)):
            declaration, _, default = param.partition("=")
            field = re.fullmatch(
                r"(.+?)\s+([A-Za-z_][A-Za-z_0-9]*)", declaration.strip(), re.S
            )
            if not field:
                raise ValueError(f"unsupported public parameter: {param}")
            cpp_type = re.sub(r"\s+", " ", field[1]).strip()
            cpp_type = re.sub(r"^const\s+", "", cpp_type).replace("&", "").strip()
            if cpp_type not in SUPPORTED_TYPES:
                raise ValueError(f"unsupported public type: {cpp_type}")
            args.append(
                {"type": cpp_type, "name": field[2], "default": default.strip()}
            )
        identity = tuple(a["type"] for a in args)
        if identity in seen:
            continue
        seen.add(identity)
        result.append(args)
    if not result:
        raise ValueError("no formal public operator() declaration found")
    return result


def strip_cache_builders(text):
    pattern = re.compile(r"template\s*<\s*>\s*struct\s+CacheKeyBuilder\s*<[^>]+>\s*\{")
    while match := pattern.search(text):
        cursor, depth = match.end(), 1
        while cursor < len(text) and depth:
            depth += (text[cursor] == "{") - (text[cursor] == "}")
            cursor += 1
        if depth or not text[cursor:].lstrip().startswith(";"):
            raise ValueError("cannot isolate legacy cache specialization")
        end = cursor + len(text[cursor:]) - len(text[cursor:].lstrip()) + 1
        text = text[: match.start()] + text[end:]
    return text


def generate(source, entries, output, provider_root=None):
    if any(
        len({entry[field] for entry in entries}) != len(entries)
        for field in ("operator", "class_name")
    ):
        raise ValueError("duplicate public compatibility operator")
    base = source / "src/base"
    included, fragments, catalog, bridges = [], [], [], {}
    output.mkdir(parents=True, exist_ok=True)
    # Copy referenced base helpers recursively. The source manifest identifies
    # the fixed declaration input, not a second handwritten schema.
    pending = ["dispatcher.h"] + [
        "base/" + entry["operator"] + ".h" for entry in entries
    ]
    if provider_root:
        for path in provider_root.rglob("*"):
            if path.is_file() and path.suffix in (".h", ".cuh", ".cc", ".cu", ".cpp"):
                pending.extend(
                    "base/" + p
                    for p in re.findall(
                        r'#include\s+"base/([^"]+)"', path.read_text(encoding="utf-8")
                    )
                )
    copied = set()
    while pending:
        name = pending.pop()
        if name in copied:
            continue
        copied.add(name)
        if name in ("operator.h", "config.h", "handle.h"):
            raw = ""
            text = "#pragma once\n#include <infini/ops/compat/operator.h>\n"
        else:
            raw = (source / "src" / name).read_text(encoding="utf-8")
            text = strip_cache_builders(raw).replace(
                '"operator.h"', "<infini/ops/compat/operator.h>"
            )
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_changed(destination, text)
        for dependency in re.findall(r'#include\s+"([^"]+)"', raw):
            sibling = Path(name).parent / dependency
            if dependency in ("operator.h", "config.h", "handle.h"):
                pending.append(dependency)
            elif (source / "src" / sibling).is_file():
                pending.append(sibling.as_posix())
            elif (source / "src" / dependency).is_file():
                pending.append(dependency)
            else:
                raise ValueError(
                    f"unresolved public header dependency: {name}: {dependency}"
                )
    for entry in entries:
        name, cls = entry["operator"], entry["class_name"]
        raw = (base / (name + ".h")).read_text(encoding="utf-8")
        source_hash = hashlib.sha256(raw.encode()).hexdigest()
        overloads = signatures(raw)
        included.append(f"#include <base/{name}.h>")
        # Export only the concrete specialization: a dllimport primary-template
        # static atomic triggers a MinGW GCC 8 ICE. The declaration must precede
        # every overload's inline accessor; its bridge owns the sole definition.
        fragments.append(
            f"template<> INFINIOPS_API std::atomic<std::size_t> CacheEpoch<{cls}>::value;"
        )
        contracts, methods, definitions, registrations = [], [], [], []
        for index, args in enumerate(overloads):
            contract = f"{cls}Overload{index}"
            types = ", ".join(a["type"] for a in args)
            signature = "(" + types + ")"
            key = f"infini.compat.{name}@1:{signature}"
            digest = hashlib.sha256((source_hash + signature).encode()).hexdigest()
            tag = contract + "Tag"
            dynamic = [
                i
                for i, a in enumerate(args)
                if cls == "TopKTopPSamplingFromLogits"
                and a["name"] in ("seed", "offset")
            ]
            ignored = (
                ", std::index_sequence<" + ", ".join(map(str, dynamic)) + ">"
                if dynamic
                else ""
            )
            contracts.append(f'''struct {tag} {{
  inline static constexpr const char* key = {json.dumps(key)};
  inline static constexpr const char* hash = "{digest}";
}};
struct {contract} : TupleContract<{tag}, std::tuple<{types}>{ignored}> {{
  using OperatorKey = {cls};
  using ExecutionFamily = compat::ExecutionFamily<{cls}>;
  inline static constexpr std::size_t overload_index = {index};
  inline static constexpr const char* operator_name = "{cls}";
  static std::size_t cache_epoch() {{
    return CacheEpoch<{cls}>::value.load(std::memory_order_relaxed);
  }}
}};''')
            bitwise = [
                i
                for i, a in enumerate(args)
                if (cls == "Mul" and a["type"] == "double")
                or (cls == "RowL2Normalize" and a["name"] == "eps")
            ]
            if bitwise:
                appends = " ".join(f"key.append(std::get<{i}>(args));" for i in bitwise)
                contracts.append(
                    f"template<> inline void append_legacy_argument_key<{contract}>(ConfigurationKey& key, const {contract}::Args& args) {{ {appends} }}"
                )
            params = ", ".join(
                "const "
                + a["type"]
                + "& "
                + a["name"]
                + ((" = " + a["default"]) if a["default"] else "")
                for a in args
            )
            values = ", ".join(a["name"] for a in args)
            tuple_expr = f"{contract}::Args{{{values}}}"
            plain_params = ", ".join(
                "const " + a["type"] + "& " + a["name"] for a in args
            )
            # A consumer must not instantiate every contract's Registry/Plan/
            # cache merely by including ops.h. Export the non-template bridge
            # and compile its body once in the owning library instead.
            for method, returns, prefix, body in (
                (
                    "make",
                    f"std::unique_ptr<Operator<{cls}>>",
                    "const Config& config, ",
                    f"return compat::make<{cls}, {contract}>(config, {tuple_expr});",
                ),
                (
                    "can",
                    "bool",
                    "const Config& config, ",
                    f"return compat::can<{contract}>(config, {tuple_expr});",
                ),
                (
                    "call",
                    "void",
                    "const Handle& handle, const Config& config, ",
                    f"compat::call<{contract}>(handle, config, {tuple_expr});",
                ),
                (
                    "invoke",
                    "void",
                    f"const Operator<{cls}>& op, const Handle& handle, ",
                    f"compat::invoke<{cls}, {contract}>(op, handle, {tuple_expr});",
                ),
                (
                    "make_default",
                    f"std::unique_ptr<Operator<{cls}>>",
                    "",
                    f"auto args = {tuple_expr}; return compat::make<{cls}, {contract}>(default_config(arguments_device(args).type()), args);",
                ),
                (
                    "call_default",
                    "void",
                    "",
                    f"auto args = {tuple_expr}; compat::call<{contract}>(Handle{{}}, default_config(arguments_device(args).type()), args);",
                ),
            ):
                methods.append(
                    f"  static INFINIOPS_API {returns} {method}({prefix}{params});"
                )
                definitions.append(
                    f"{returns} Binding<{cls}>::{method}({prefix}{plain_params}) {{ {body} }}"
                )
            registrations.append(
                f'    add_overload<{cls}, Concrete, {contract}>(registry, "{cls}", id, device, slot, qualification...);'
            )
            catalog.append(
                {
                    "operator": name,
                    "class_name": cls,
                    "key": key,
                    "hash": digest,
                    "source_sha256": source_hash,
                    "arguments": args,
                    "dynamic_arguments": dynamic,
                    "execution_family": {
                        "cpp_type": f"compat::ExecutionFamily<{cls}>",
                        "protocol_version": 1,
                        "invocation_state_cpp_type": "compat::InvocationState",
                        "invocation_state_protocol_version": 1,
                        "configuration_update_protocol_version": 1,
                        "configuration_cache_projection": "pinned_legacy_key",
                        "overload_index": index,
                        "qualification_source": "provider_source_manifest",
                        "requires_pinned_qualification": True,
                        "qualification_granted": False,
                    },
                }
            )
        fragments.extend(contracts)
        alternatives = ", ".join(
            f"{cls}Overload{index}::Args" for index in range(len(overloads))
        )
        cases = "\n".join(
            f"      case {index}: return std::forward<Visitor>(visitor)(ContractTag<{cls}Overload{index}>{{}}, std::get<{index}>(args));"
            for index in range(len(overloads))
        )
        # The family describes invocation of an already selected instance. It
        # neither selects providers nor grants a native execution qualification;
        # that authority remains with the manifest-pinned provider assembly.
        fragments.append(f"""template<> struct ExecutionFamily<{cls}> {{
  using Args = std::variant<{alternatives}>;
  using InvocationState = compat::InvocationState;
  using ConfigurationUpdate = std::unique_ptr<Config>;
  inline static constexpr std::size_t protocol_version = 1;
  template<class Visitor>
  static decltype(auto) visit(const Args& args, Visitor&& visitor) {{
    switch (args.index()) {{
{cases}
      default: throw std::bad_variant_access();
    }}
  }}
}};""")
        automatic = (
            "true" if re.search(r"kAutomaticDefault\s*=\s*true", raw) else "false"
        )
        fragments.append(f"""template<> struct Binding<{cls}> {{
  static INFINIOPS_API std::vector<std::size_t> indices(const Device::Type& device);
  static INFINIOPS_API Config default_config(const Device::Type& device);
  template<class Concrete, class... QualificationArgs> static void add(sdk::Registry& registry, const std::string& id, Device::Type device, std::size_t slot, QualificationArgs... qualification) {{
{chr(10).join(registrations)}
  }}
{chr(10).join(methods)}
}};""")
        bridges[
            f"compat_{name}.cc"
        ] = f'''// Generated compatibility bridge; compiled once by the SDK.
#include <infini/ops/compat/generated.h>
namespace infini::ops::compat {{
template<> INFINIOPS_API std::atomic<std::size_t> CacheEpoch<{cls}>::value{{0}};
std::vector<std::size_t> Binding<{cls}>::indices(const Device::Type& device) {{
  return sdk::global_registry().legacy_indices("{cls}", device);
}}
Config Binding<{cls}>::default_config(const Device::Type& device) {{
  if (!compat::device_enabled(device)) throw std::invalid_argument("operator device is not enabled");
  auto values = indices(device);
  if (values.empty()) throw std::invalid_argument("operator has no active implementation for this device");
  if ({automatic}) return Config::Automatic();
  Config result; result.set_implementation_index(values.front()); return result;
}}
{chr(10).join(definitions)}
}}
'''
    target = output / "infini/ops/compat/generated.h"
    target.parent.mkdir(parents=True, exist_ok=True)
    configuration = [
        "inline ConfigurationKey configuration_key(const Config& config) {",
        "  ConfigurationKey result;",
        "  if (typeid(config) == typeid(Config)) { result.known = true; result.append(0); }",
    ]
    classes = {entry["class_name"] for entry in entries}
    for cls, config_cls, tag, fields in (
        ("Gemm", "GemmConfig", 1, ["typed.fp32_precision()"]),
        (
            "FlashAttnWithKvcache",
            "FlashAttnWithKvcacheConfig",
            2,
            ["typed.logical_kv_upper_bound()"],
        ),
        ("TopkSoftmax", "TopkSoftmaxConfig", 3, ["typed.softcap()", "typed.min_sum()"]),
    ):
        if cls in classes:
            values = " ".join(f"result.append({field});" for field in fields)
            configuration.append(
                f"  else if (typeid(config) == typeid({config_cls})) {{ const auto& typed = static_cast<const {config_cls}&>(config); result.known = true; result.append({tag}); {values} }}"
            )
    configuration.extend(
        [
            "  result.append(config.implementation_index());",
            "  result.append(config.needs_implementation_resolution());",
            "  return result;",
            "}",
        ]
    )
    configuration.extend(
        [
            "inline std::shared_ptr<const Config> configuration_snapshot(const Config& config) {",
            "  if (typeid(config) == typeid(Config)) return std::make_shared<const Config>(static_cast<const Config&>(config));",
        ]
    )
    for cls, config_cls in (
        ("Gemm", "GemmConfig"),
        ("FlashAttnWithKvcache", "FlashAttnWithKvcacheConfig"),
        ("TopkSoftmax", "TopkSoftmaxConfig"),
    ):
        if cls in classes:
            configuration.append(
                f"  if (typeid(config) == typeid({config_cls})) return std::make_shared<const {config_cls}>(static_cast<const {config_cls}&>(config));"
            )
    configuration.extend(
        [
            "  return {}; // Unknown dynamic objects are never sliced.",
            "}",
            "template<class Key> ConfigurationKey legacy_configuration_key(const Config& config) {",
            "  ConfigurationKey result; result.known = true;",
            "  result.append(config.implementation_index());",
        ]
    )
    for cls, fields in (
        ("Gemm", ["static_cast<int>(GemmConfig::PrecisionFrom(config))"]),
        ("FlashAttnWithKvcache", ["FlashAttnWithKvcacheConfig::BoundFrom(config)"]),
        (
            "TopkSoftmax",
            [
                "legacy_config_float(TopkSoftmaxConfig::SoftcapFrom(config))",
                "legacy_config_float(TopkSoftmaxConfig::MinSumFrom(config))",
            ],
        ),
    ):
        if cls in classes:
            values = " ".join(f"result.append({field});" for field in fields)
            configuration.append(
                f"  if constexpr (std::is_same_v<Key, {cls}>) {{ {values} }}"
            )
    configuration.extend(["  return result;", "}"])
    write_changed(
        target,
        "#pragma once\n#include <variant>\n#include <utility>\n"
        "#include <infini/ops/compat/provider.h>\n"
        + "\n".join(included)
        + "\nnamespace infini::ops::compat {\n"
        + "\n".join(configuration)
        + "\n"
        + "\n".join(fragments)
        + "\n}\n",
    )
    # Compatibility mode is always set by the configured SDK's build_config.h.
    # Remove the earlier generated marker so ON/OFF installs cannot inherit it.
    (target.parent / "enabled.h").unlink(missing_ok=True)
    write_changed(output / "compat-catalog.json", json.dumps(catalog, indent=2) + "\n")
    write_bridges(output, bridges)
    return catalog


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--operators", nargs="*")
    parser.add_argument("--provider-root", type=Path)
    options = parser.parse_args()
    entries = json.loads(options.inventory.read_text(encoding="utf-8"))["profile"][
        "entries"
    ]
    if options.operators:
        entries = [e for e in entries if e["class_name"] in options.operators]
        if len(entries) != len(options.operators):
            raise ValueError("unknown or duplicate requested operator")
    generate(options.source, entries, options.output, options.provider_root)
