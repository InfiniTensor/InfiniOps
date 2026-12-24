#!/usr/bin/env python3
"""Import fixed public C++ declarations into the single Registry/Plan ABI.

This importer deliberately accepts a bounded C++ declaration grammar. It fails
closed on signatures it cannot represent. Converged operators read signatures
from an explicit canonical-contract facade map and audit them against the frozen
header; other operators continue importing the fixed declarations. Generated
tuples and compatibility overloads are not edited.
Kernel metadata bodies remain source, but old CacheKeyBuilder specializations
are removed: they are never part of new dispatch or caching.
"""

import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import re


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def read_mapping_inputs(paths, contracts):
    return _read_mapping_inputs(paths, contracts)[0]


def wire_mapping(value, *, private=False):
    """Expand short adapter names without changing the published mapping.

    Only a bare identifier opts in. Qualified names, including external
    adapters, are literal. The old suffix used the contract revision, not
    the qualification calling protocol. It belongs only in the wire record.
    """
    if "provider_qualification" not in value:
        return value
    result = copy.deepcopy(value)
    suffix = "" if private else f"_v{value['contract']['version']}"

    def expand(node, key="symbol"):
        name = node.get(key) if isinstance(node, dict) else None
        if isinstance(name, str) and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name):
            if re.search(r"_v[0-9]+$", name):
                raise ValueError("short adapter names cannot have a version suffix")
            node[key] = f"infini::ops::compat::native_qualification::{name}{suffix}"

    qualification = result["provider_qualification"]
    if not isinstance(qualification, dict) or not isinstance(result["overloads"], list):
        raise ValueError("invalid qualification or overload collection")
    expand(qualification)
    expand(qualification.get("native_config"))
    for projection in result["overloads"]:
        if not isinstance(projection, dict):
            raise ValueError("invalid compatibility overload mapping")
        for field in ("canonical_arguments", "canonical_attributes", "derived_arguments"):
            items = projection.get(field)
            if isinstance(items, dict):
                for node in items.values():
                    expand(node, "symbol" if field == "derived_arguments" else "native_conversion")
    return result


def _read_mapping_inputs(paths, contracts, *, shared_headers=None):
    """Resolve facade mappings and typed additions against one normalized catalog."""
    catalog = {}
    reader_spec = importlib.util.spec_from_file_location(
        "_compat_canonical_contract_reader",
        Path(__file__).resolve().parents[2] / "tools/generate_contracts.py",
    )
    reader = importlib.util.module_from_spec(reader_spec)
    reader_spec.loader.exec_module(reader)
    for path in contracts:
        spec = reader.read_contract(path)
        identity = (spec["id"], spec["version"], spec["overload"])
        if identity in catalog:
            raise ValueError("duplicate canonical contract identity")
        canonical = reader.canonical_contract(spec)
        catalog[identity] = (spec, hashlib.sha256(canonical.encode()).hexdigest())
    mappings = {}
    for path in paths:
        value = json.loads(
            Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_object
        )
        if shared_headers is not None:
            if not isinstance(value, dict) or not all(isinstance(value.get(key), str)
                                                       for key in ("public_class", "frozen_header_sha256")):
                raise ValueError("invalid shared projection identity")
            if (value["public_class"], value["frozen_header_sha256"]) not in shared_headers:
                continue
            if value.get("declaration_only") is True:
                continue  # A different product's rejection is not transferable.
        if isinstance(value, dict) and value.get("declaration_only") is True:
            if (set(value) != {"version", "declaration_only", "public_class", "frozen_header_sha256", "overloads"}
                or type(value["version"]) is not int or value["version"] != 1
                or not isinstance(value["public_class"], str)
                or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", value["public_class"])
                or not isinstance(value["frozen_header_sha256"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", value["frozen_header_sha256"])
                or not isinstance(value["overloads"], list) or not value["overloads"]):
                raise ValueError("invalid frozen declaration-only mapping")
            for projection in value["overloads"]:
                if (not isinstance(projection, dict) or set(projection) != {"arguments", "execution", "reason"}
                    or projection["execution"] != "legacy_unsupported"
                    or not isinstance(projection["reason"], str) or not projection["reason"].strip()):
                    raise ValueError("declaration-only mapping must contain explicit frozen rejections")
                validate_formal_arguments(projection["arguments"])
            if mappings.get(value["public_class"]):
                raise ValueError("duplicate compatibility class mapping")
            mappings[value["public_class"]] = [{"mapping": value, "path": Path(path).name,
                "spec": None, "hash": None, "mapping_hash": hashlib.sha256(json.dumps(
                    value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()}]
            continue
        if (
            set(value)
            != {
                "version",
                "contract",
                "public_class",
                "frozen_header_sha256",
                "canonical_prepare_overload",
                "default_implementation_index",
                "provider_qualification",
                "overloads",
            }
            or type(value["version"]) is not int
            or value["version"] != 1
        ):
            raise ValueError("unsupported compatibility mapping fields/version")
        reference = value["contract"]
        if (
            set(reference) != {"id", "version", "overload"}
            or type(reference["version"]) is not int
        ):
            raise ValueError("invalid canonical contract reference")
        identity = (reference["id"], reference["version"], reference["overload"])
        if identity not in catalog:
            if shared_headers is not None:
                continue  # Not in the selected typed product.
            raise ValueError(
                "compatibility mapping references an absent canonical contract"
            )
        existing = mappings.get(value["public_class"], [])
        if any(row["mapping"].get("declaration_only") or row["mapping"]["contract"] == reference for row in existing):
            raise ValueError("duplicate compatibility class mapping")
        if not re.fullmatch(
            r"[A-Za-z_][A-Za-z_0-9]*", value["public_class"]
        ) or not re.fullmatch(r"[0-9a-f]{64}", value["frozen_header_sha256"]):
            raise ValueError("invalid compatibility class or source fingerprint")
        if (
            type(value["canonical_prepare_overload"]) is not int
            or type(value["default_implementation_index"]) is not int
            or not 0 <= value["default_implementation_index"] < 32
        ):
            raise ValueError("invalid compatibility constructor/default index")
        original = value
        value = wire_mapping(original)
        qualification = value["provider_qualification"]
        # Version 1 is the pure qualification calling protocol, not a selector
        # for semantic implementations. Those are named by symbol/contract.
        if (
            set(qualification) - {"check_native_support", "native_config"} != {"header", "symbol", "version"}
            or type(qualification.get("check_native_support", False)) is not bool
            or type(qualification["version"]) is not int
            or qualification["version"] != 1
            or not re.fullmatch(
                r"(?:[A-Za-z_][A-Za-z_0-9]*/)+[A-Za-z_][A-Za-z_0-9]*\.h",
                qualification["header"],
            )
            or not re.fullmatch(
                r"(?:[A-Za-z_][A-Za-z_0-9]*::)+[A-Za-z_][A-Za-z_0-9]*",
                qualification["symbol"],
            )
        ):
            raise ValueError("invalid versioned provider qualification reference")
        spec, digest = catalog[identity]
        tensors = {field["name"]: reader.tensor_cpp_type(field) for field in spec["tensors"]}
        attrs = {field["name"]: field for field in spec["attributes"]}
        invocation = {field["name"]: field["type"] for field in spec.get("invocation", [])}
        config = qualification.get("native_config")
        config_attrs = set()
        if config is not None:
            if (not isinstance(config, dict) or set(config) != {"type", "symbol", "attributes"}
                or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", config["type"])
                or not re.fullmatch(r"(?:[A-Za-z_][A-Za-z_0-9]*::)+[A-Za-z_][A-Za-z_0-9]*", config["symbol"])
                or not isinstance(config["attributes"], list)
                or not config["attributes"]
                or any(not isinstance(name, str) or name not in attrs for name in config["attributes"])
                or len(set(config["attributes"])) != len(config["attributes"])):
                raise ValueError("invalid native configuration projection")
            config_attrs = set(config["attributes"])
        overloads = value["overloads"]
        if (
            not isinstance(overloads, list)
            or not overloads
            or not 0 <= value["canonical_prepare_overload"] < len(overloads)
        ):
            raise ValueError("invalid mapped overload collection")
        for overload in overloads:
            mode = overload.get("execution")
            fields = {"arguments", "execution"}
            if mode == "native_overload":
                fields |= {"canonical_arguments", "canonical_attributes"}
                if "invoke_with_prepared_attributes" in overload:
                    fields.add("invoke_with_prepared_attributes")
                    if (overload["invoke_with_prepared_attributes"] is not True
                            or not attrs or invocation
                            or any(set(src) != {"literal", "type"}
                                   for src in overload["canonical_attributes"].values())):
                        raise ValueError("only literal defaults can inherit prepared attributes")
                if invocation:
                    fields.add("canonical_invocation")
                fields |= {"metadata_arguments", "fixed_arguments", "derived_arguments"} & overload.keys()
            elif mode == "legacy_unsupported":
                fields.add("reason")
            else:
                raise ValueError("unsupported compatibility overload mapping")
            if set(overload) != fields:
                raise ValueError("unsupported compatibility overload mapping")
            arguments = overload["arguments"]
            validate_formal_arguments(arguments)
            formal = {arg["name"]: arg["type"] for arg in arguments}
            if len(formal) != len(arguments):
                raise ValueError("duplicate mapped formal argument")
            if mode == "legacy_unsupported":
                if not isinstance(overload["reason"], str) or not overload["reason"].strip():
                    raise ValueError("legacy-only overload requires the pinned rejection reason")
                continue
            if set(overload["canonical_arguments"]) != set(tensors) or set(
                overload["canonical_attributes"]
            ) != set(attrs) - config_attrs:
                raise ValueError(
                    "compatibility mapping does not cover the canonical fields"
                )
            consumed = []
            runtime = overload.get("canonical_invocation", {})
            if not isinstance(runtime, dict) or set(runtime) != set(invocation):
                raise ValueError("compatibility mapping does not cover invocation scalars")
            for field, argument in runtime.items():
                if not isinstance(argument, str) or formal.get(argument) != invocation[field]:
                    raise ValueError("mapped invocation type differs")
                consumed.append(argument)
            for field, argument in overload["canonical_arguments"].items():
                # An audited short facade may omit an optional tensor. This
                # describes its null default; modern preparation still uses a
                # complete overload with explicit native arguments below.
                if argument is None and tensors[field] == "std::optional<Tensor>":
                    continue
                if isinstance(argument, dict):
                    if (set(argument) != {"argument", "native_conversion", "inputs"}
                        or tensors[field] != "std::optional<Tensor>"
                        or not isinstance(argument["argument"], str)
                        or formal.get(argument["argument"]) != "Tensor"
                        or not isinstance(argument["native_conversion"], str)
                        or not re.fullmatch(r"(?:[A-Za-z_][A-Za-z_0-9]*::)+[A-Za-z_][A-Za-z_0-9]*", argument["native_conversion"])
                        or not isinstance(argument["inputs"], list) or not argument["inputs"]
                        or argument["inputs"][0] != field
                        or any(not isinstance(name, str) or name not in tensors for name in argument["inputs"])):
                        raise ValueError("mapped tensor type differs: invalid native optional tensor conversion")
                    consumed.append(argument["argument"])
                    continue
                if not isinstance(argument, str) or formal.get(argument) != tensors[field]:
                    raise ValueError("mapped tensor type differs")
                consumed.append(argument)
            metadata = overload.get("metadata_arguments", {})
            if not isinstance(metadata, dict):
                raise ValueError("invalid metadata-only argument projection")
            for argument, field in metadata.items():
                if formal.get(argument) != "Tensor" or tensors.get(field) != "Tensor":
                    raise ValueError("metadata-only argument must borrow a canonical tensor")
                consumed.append(argument)
            derived = overload.get("derived_arguments", {})
            if not isinstance(derived, dict):
                raise ValueError("invalid metadata-derived native arguments")
            for argument, source in derived.items():
                if (argument not in formal or formal[argument] == "std::vector<Tensor>" or
                    not isinstance(source, dict) or set(source) != {"symbol", "inputs"} or
                    not isinstance(source["symbol"], str) or not re.fullmatch(
                        r"(?:[A-Za-z_][A-Za-z_0-9]*::)+[A-Za-z_][A-Za-z_0-9]*", source["symbol"]) or
                    not isinstance(source["inputs"], list) or not source["inputs"] or
                    any(not isinstance(field, str) or field not in tensors for field in source["inputs"])):
                    raise ValueError("invalid metadata-derived native argument projection")
                consumed.append(argument)
            fixed = overload.get("fixed_arguments", {})
            if not isinstance(fixed, dict):
                raise ValueError("invalid fixed native argument projection")
            for argument, reason in fixed.items():
                if (not formal.get(argument, "").startswith("std::optional<")
                    or not isinstance(reason, str) or not reason.strip()):
                    raise ValueError("fixed native arguments require an optional type and a reason")
                consumed.append(argument)
            for field, source in overload["canonical_attributes"].items():
                if set(source) == {"argument"}:
                    argument = source["argument"]
                    if formal.get(argument) != attrs[field]["type"]:
                        raise ValueError("mapped attribute type differs")
                    consumed.append(argument)
                elif set(source) == {"argument", "native_conversion"}:
                    argument = source["argument"]
                    conversion = source["native_conversion"]
                    if (argument not in formal or formal[argument] == "Tensor"
                        or not isinstance(conversion, str)
                        or not re.fullmatch(r"(?:[A-Za-z_][A-Za-z_0-9]*::)+[A-Za-z_][A-Za-z_0-9]*", conversion)):
                        raise ValueError("invalid native attribute conversion")
                    consumed.append(argument)
                elif set(source) == {"optional_argument"}:
                    argument = source["optional_argument"]
                    if attrs[field]["type"] != f"std::optional<{formal.get(argument)}>":
                        raise ValueError("mapped optional attribute type differs")
                    consumed.append(argument)
                elif set(source) == {"literal", "type"}:
                    if (
                        source["type"] != attrs[field]["type"]
                        or source["literal"] != attrs[field]["default"]
                    ):
                        raise ValueError(
                            "mapped default differs from the canonical default"
                        )
                    reader.attribute_literal(source["type"], source["literal"])
                else:
                    raise ValueError("unsupported attribute projection")
            if sorted(consumed) != sorted(formal):
                raise ValueError(
                    "mapped formal argument is missing or used more than once"
                )
        selected = overloads[value["canonical_prepare_overload"]]
        if selected["execution"] != "native_overload":
            raise ValueError("canonical preparation cannot use an unsupported legacy overload")
        if any(source is None for source in selected["canonical_arguments"].values()):
            raise ValueError("canonical preparation requires explicit tensor arguments")
        if any(
            "argument" not in source and not ("literal" in source and source["type"] == "bool")
            for source in selected["canonical_attributes"].values()
        ):
            raise ValueError(
                "canonical preparation requires explicit attribute arguments"
            )
        map_hash = hashlib.sha256(
            json.dumps(
                value, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest()
        mappings.setdefault(value["public_class"], []).append({
            "mapping": value,
            "native": wire_mapping(original, private=True),
            "spec": spec,
            "hash": digest,
            "path": Path(path).name,
            "mapping_hash": map_hash,
        })
    return mappings, [spec for spec, _ in catalog.values()]


def match_legacy_overloads(overloads, mappings, frozen_digest, *, require_complete=True):
    """Audit each declared projection and keep the frozen header's ordinals."""
    by_types = {tuple(arg["type"] for arg in signature): index
                for index, signature in enumerate(overloads)}
    by_index = {}
    preparations = []
    for mapped in mappings:
        mapping = mapped["mapping"]
        if mapping["frozen_header_sha256"] != frozen_digest:
            raise ValueError("mapped frozen declaration fingerprint differs")
        indices = []
        for projection in mapping["overloads"]:
            signature = [dict(arg, default=arg.get("default", "")) for arg in projection["arguments"]]
            index = by_types.get(tuple(arg["type"] for arg in signature))
            if index is None or overloads[index] != signature:
                raise ValueError("explicit compatibility signatures differ from the frozen header audit")
            if index in by_index:
                raise ValueError("duplicate legacy overload mapping")
            by_index[index] = (mapped, projection)
            indices.append(index)
        if indices != sorted(indices):
            raise ValueError("explicit compatibility signatures differ from the frozen header order")
        if not mapping.get("declaration_only"):
            preparations.append((indices[mapping["canonical_prepare_overload"]], mapped))
    if require_complete and mappings and len(by_index) != len(overloads):
        raise ValueError("explicit compatibility signatures do not cover the frozen header")
    return by_index, sorted(preparations)


def write_changed(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8", newline="\n")


def update_header_ownership(output, headers):
    ownership = output.parent / f".{output.name}-compat-generated-headers.json"
    if ownership.exists():
        previous = json.loads(ownership.read_text(encoding="utf-8"))
        if not isinstance(previous, list) or any(
            not isinstance(name, str) or not re.fullmatch(r"[\w/]+\.h", name)
            or any(not component for component in name.split("/"))
            for name in previous
        ):
            raise ValueError("invalid compatibility header ownership record")
        root = output.resolve()
        stale = [output / name for name in set(previous) - headers]
        if any(not path.parent.resolve().is_relative_to(root) for path in stale):
            raise ValueError("generated header path escapes compatibility include directory")
        for path in stale:
            path.unlink(missing_ok=True)
    write_changed(ownership, json.dumps(sorted(headers)) + "\n")


def verified_additional_headers(source, additional_source, *, replace=False):
    if additional_source is None:
        return {}
    manifest = json.loads((additional_source / "public-inputs.json").read_text(encoding="utf-8"))
    primary_manifest = source / "public-inputs.json"
    primary_headers = (json.loads(primary_manifest.read_text(encoding="utf-8"))["files"]
                       if primary_manifest.is_file() else {})
    headers = {}
    for name, digest in manifest["files"].items():
        if not re.fullmatch(r"src/base/(?:[\w]+/)*[\w]+\.h", name):
            raise ValueError(f"invalid additional legacy header path: {name}")
        in_primary = name in primary_headers or (source / name).is_file()
        if in_primary and not replace:
            raise ValueError(f"additional legacy header overlaps the primary source: {name}")
        if replace and not in_primary:
            raise ValueError(f"legacy declaration override has no primary header: {name}")
        path = additional_source / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"additional legacy header hash mismatch: {name}")
        headers[name.removeprefix("src/")] = path
    return headers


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


def validate_formal_arguments(arguments):
    if not isinstance(arguments, list) or not arguments:
        raise ValueError("missing mapped formal arguments")
    for arg in arguments:
        if (not isinstance(arg, dict) or set(arg) - {"default"} != {"name", "type"}
            or not isinstance(arg.get("default", ""), str)
            or not isinstance(arg["type"], str) or arg["type"] not in SUPPORTED_TYPES
            or not isinstance(arg["name"], str)
            or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", arg["name"])):
            raise ValueError("invalid mapped formal argument")
    if len({arg["name"] for arg in arguments}) != len(arguments):
        raise ValueError("duplicate mapped formal argument")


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


def configuration_code(class_names, declarations):
    # All three protocols must cover the same set of exact dynamic types.
    # Fixed Calls use the historical projection from Config, while typed
    # providers retain the complete object, including its original fields.
    exact_keys, snapshots, projected_keys = [], [], []
    tags = {0}  # base Config
    for cls, declaration in declarations.items():
        tag = declaration["tag"]
        if (type(tag) is not int or tag <= 0 or tag in tags or not declaration["fields"]):
            raise ValueError(f"invalid legacy configuration declaration: {cls}")
        tags.add(tag)
        if cls not in class_names:
            continue
        config_cls = cls + "Config"
        fields, projections = [], []
        for getter, project, encoding in declaration["fields"]:
            if not all(re.fullmatch(r"[a-zA-Z_]\w*", value) for value in (getter, project)):
                raise ValueError(f"invalid legacy configuration field: {cls}")
            value = f"{config_cls}::{project}(config)"
            if encoding == "integer":
                value = f"static_cast<int>({value})"
            elif encoding == "float":
                value = f"legacy_config_float({value})"
            elif encoding != "exact":
                raise ValueError(f"unknown legacy key encoding: {encoding}")
            fields.append(f"result.append(typed.{getter}());")
            projections.append(f"result.append({value});")
        exact_keys.append(
            f"  else if (typeid(config) == typeid({config_cls})) {{ "
            f"const auto& typed = static_cast<const {config_cls}&>(config); "
            f"result.known = true; result.append({tag}); {' '.join(fields)} }}"
        )
        snapshots.append(
            f"  if (typeid(config) == typeid({config_cls})) "
            f"return std::make_shared<const {config_cls}>(static_cast<const {config_cls}&>(config));"
        )
        projected_keys.append(
            f"  if constexpr (std::is_same_v<Key, {cls}>) {{ {' '.join(projections)} }}"
        )
    return [
        "inline ConfigurationKey configuration_key(const Config& config) {",
        "  ConfigurationKey result;",
        "  if (typeid(config) == typeid(Config)) { result.known = true; result.append(0); }",
        *exact_keys,
        "  result.append(config.implementation_index());",
        "  result.append(config.needs_implementation_resolution());",
        "  result.append(config.is_product_default());",
        "  return result;",
        "}",
        "inline std::shared_ptr<const Config> configuration_snapshot(const Config& config) {",
        "  if (typeid(config) == typeid(Config)) return std::make_shared<const Config>(static_cast<const Config&>(config));",
        *snapshots,
        "  return {}; // Unknown dynamic objects are never sliced.",
        "}",
        "template<class Key> ConfigurationKey legacy_configuration_key(const Config& config) {",
        "  ConfigurationKey result; result.known = true;",
        "  result.append(config.implementation_index());",
        "  result.append(config.is_product_default());",
        "  result.append(config.needs_implementation_resolution());",
        *projected_keys,
        "  return result;",
        "}",
    ]


def generate(
    primary_source,
    entries,
    output,
    provider_root=None,
    contract_catalog=(),
    compatibility_maps=(),
    additional_source=None,
    fixed_cpu_slots=None,
    declaration_overrides=None,
    fixed_device_slots=None,
    extensions=None,
    additions=(),
    public_members=(),
    projection_maps=(),
):
    if any(
        len({entry[field] for entry in entries}) != len(entries)
        for field in ("operator", "class_name")
    ):
        raise ValueError("duplicate public compatibility operator")
    additional_headers = verified_additional_headers(primary_source, additional_source)
    additional_headers.update(
        verified_additional_headers(primary_source, declaration_overrides, replace=True)
    )

    def header_source(name):
        return additional_headers.get(name, primary_source / "src" / name)

    members = {f"base/{p.stem}.h": p.read_text(encoding="utf8") for p in public_members}
    if len(members) != len(public_members) or members.keys() - {
        "base/" + entry["operator"] + ".h" for entry in entries
    }:
        raise ValueError("public member extension must match a selected legacy class")
    if projection_maps and compatibility_maps:
        raise ValueError("shared projections cannot replace canonical registrations")
    shared = {(e["class_name"], hashlib.sha256(header_source(f"base/{e['operator']}.h").read_bytes()).hexdigest())
              for e in entries} if projection_maps else None
    mappings, normalized = _read_mapping_inputs(projection_maps or compatibility_maps, contract_catalog,
                                                shared_headers=shared)
    if set(mappings) - {entry["class_name"] for entry in entries}:
        raise ValueError("compatibility map class is absent from the selected catalog")
    fixed_slots = {"Cpu": {} if fixed_cpu_slots is None else fixed_cpu_slots}
    class_names = {entry["class_name"] for entry in entries}
    cache_schema = json.loads(Path(__file__).with_name("cache_schema.json").read_bytes(),
                              object_pairs_hook=unique_object)
    for device, by_class in (fixed_device_slots or {}).items():
        if device == "Cpu" or not re.fullmatch("[A-Z][A-Za-z0-9]*", device):
            raise ValueError(f"invalid fixed-slot device: {device}")
        fixed_slots[device] = by_class
    for device, by_class in fixed_slots.items():
        if not isinstance(by_class, dict) or by_class.keys() - class_names:
            raise ValueError(f"fixed {device} slots must refer to selected compatibility classes")
        for cls, slots in by_class.items():
            candidates = slots if isinstance(slots, list) else [slots]
            if (not candidates or any(type(slot) is not int or slot < 0 for slot in candidates)
                    or len(set(candidates)) != len(candidates)):
                raise ValueError(f"invalid fixed {device} slot for {cls}")
    included, fragments, catalog, bridges = [], [], [], {}
    output.mkdir(parents=True, exist_ok=True)
    # Copy referenced base helpers recursively. The source manifest identifies
    # the fixed declaration input, not a second handwritten schema.
    pending = ["dispatcher.h", "config.h", "handle.h"] + [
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
            raw = header_source(name).read_text(encoding="utf-8")
            text = strip_cache_builders(raw).replace(
                '"operator.h"', "<infini/ops/compat/operator.h>"
            )
        if name in members:
            text, count = re.subn(r"(class \w+ : public Operator<\w+> \{\s*public:)",
                                  lambda m: m[0] + "\n" + members[name], text)
            if count != 1:
                raise ValueError(f"cannot extend public class in {name}")
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_changed(destination, text)
        for dependency in re.findall(r'#include\s+"([^"]+)"', raw):
            sibling = Path(name).parent / dependency
            if dependency in ("operator.h", "config.h", "handle.h"):
                pending.append(dependency)
            elif header_source(sibling.as_posix()).is_file():
                pending.append(sibling.as_posix())
            elif header_source(dependency).is_file():
                pending.append(dependency)
            else:
                raise ValueError(
                    f"unresolved public header dependency: {name}: {dependency}"
                )
    for entry in entries:
        name, cls = entry["operator"], entry["class_name"]
        class_slots = {device: by_class[cls] for device, by_class in fixed_slots.items() if cls in by_class}
        private_includes, canonical_definitions = [], []
        source_header = header_source(f"base/{name}.h")
        raw = source_header.read_text(encoding="utf-8")
        source_hash = hashlib.sha256(raw.encode()).hexdigest()
        overloads = signatures(raw)
        class_maps = mappings.get(cls, [])
        by_index, preparations = match_legacy_overloads(
            overloads, class_maps,
            hashlib.sha256(source_header.read_bytes()).hexdigest() if class_maps else "",
            require_complete=not projection_maps,
        )
        if projection_maps:
            # Only borrow successful projections. Rejections belong to the
            # originating profile and cannot describe a different product.
            by_index = {i: item for i, item in by_index.items()
                        if item[1]["execution"] != "legacy_unsupported"}
            preparations = []  # No canonical view, qualification or second registration.
        # Keep the pinned ABI's indices and projection audit independent of
        # additional source-level forms. A permutation reuses its target
        # contract and cache; only a new semantic form gets a new tuple.
        forwards, guards, dynamic_extensions = {}, {}, {}
        frozen_count = len(overloads)
        extra = extensions / (name + ".json") if extensions else None
        if extra and extra.is_file():
            specs = json.loads(extra.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
            for spec in specs:
                args, = signatures(spec["signature"])
                names = {a["name"]: a["type"] for a in args}
                if len(names) != len(args) or any(
                    [a["type"] for a in sig] == list(names.values()) for sig in overloads
                ):
                    raise ValueError("duplicate extended signature or argument")
                if "forward" in spec:
                    index = spec["forward"]
                    if type(index) is not int or not 0 <= index < frozen_count:
                        raise ValueError("invalid extended forwarding index")
                    expected = {a["name"]: a["type"] for a in overloads[index]}
                    if expected != names:
                        raise ValueError("incompatible extended forwarding signature")
                    forwards[len(overloads)] = index
                    if "forward_guard" in spec:
                        symbol = spec["forward_guard"]
                        if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", symbol) or index in guards:
                            raise ValueError("invalid overload guard")
                        guards[index] = symbol
                else:
                    runtime = spec.get("dynamic_arguments", [])
                    if not isinstance(runtime, list) or not set(runtime) <= names.keys():
                        raise ValueError("invalid dynamic arguments")
                    dynamic_extensions[len(overloads)] = runtime
                overloads.append(args)
        for _, mapped in preparations:
            included.append(
                f"#include <infini/ops/contracts/{mapped['spec']['functional_name']}.h>"
            )
            qualifier = f"#include <{mapped['mapping']['provider_qualification']['header']}>"
            if qualifier not in private_includes:
                private_includes.append(qualifier)
        included.append(f"#include <base/{name}.h>")
        # Export only the concrete specialization: a dllimport primary-template
        # static atomic triggers a MinGW GCC 8 ICE. The declaration must precede
        # every overload's inline accessor; its bridge owns the sole definition.
        fragments.append(
            f"template<> INFINIOPS_API std::atomic<std::size_t> CacheEpoch<{cls}>::value;"
        )
        contracts, methods, definitions, registrations = [], [], [], []
        fixed_overloads = []
        for index, args in enumerate(overloads):
            contract = f"{cls}Overload{index}"
            types = ", ".join(a["type"] for a in args)
            signature = "(" + types + ")"
            key = f"infini.compat.{name}@1:{signature}"
            digest = hashlib.sha256((source_hash + signature).encode()).hexdigest()
            tag = contract + "Tag"
            # Keep the frozen import convention only for inventory-only consumers.
            runtime_args = (by_index[index][1].get("canonical_invocation", {}).values()
                            if not projection_maps and index in by_index else
                            cache_schema["invocation"].get(cls, ()))
            runtime_args = dynamic_extensions.get(index, runtime_args)
            dynamic = [i for i, a in enumerate(args) if a["name"] in runtime_args]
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
            exact_args = cache_schema["bitwise"].get(cls, {})
            bitwise = [i for i, a in enumerate(args) if exact_args.get(a["name"]) == a["type"]]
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
            slot_guard = can_guard = ""
            if class_slots:
                if not args or args[0]["type"] not in ("Tensor", "std::vector<Tensor>"):
                    raise ValueError(f"fixed device slots require a tensor argument for {cls}")
                device = (f"{args[0]['name']}.device()" if args[0]["type"] == "Tensor"
                          else f"arguments_device({tuple_expr})")
                mismatches = []
                for backend, slots in class_slots.items():
                    candidates = [f"fixed_{backend.lower()}_slot"] if type(slots) is int else slots
                    invalid_slot = " && ".join(f"config.implementation_index() != {slot}" for slot in candidates)
                    mismatches.append(f"({device}.type() != Device::Type::k{backend} || ({invalid_slot}))")
                slot_mismatch = " && ".join(mismatches)
                slot_guard = f"if ({slot_mismatch}) std::abort(); "
                can_guard = f"if ({slot_mismatch}) return false; "
            plain_params = ", ".join(
                "const " + a["type"] + "& " + a["name"] for a in args
            )
            forwarding = forwards.get(index)
            if forwarding is not None:
                ordered = ", ".join(a["name"] for a in overloads[forwarding])
            # A consumer must not instantiate every contract's Registry/Plan/
            # cache merely by including ops.h. Export the non-template bridge
            # and compile its body once in the owning library instead.
            for method, returns, prefix, body in (
                (
                    "make",
                    f"std::unique_ptr<Operator<{cls}>>",
                    "const Config& config, ",
                    slot_guard + f"return compat::make<{cls}, {contract}>(config, {tuple_expr});",
                ),
                (
                    "can",
                    "bool",
                    "const Config& config, ",
                    can_guard + f"return compat::can<{contract}>(config, {tuple_expr});",
                ),
                (
                    "call",
                    "void",
                    "const Handle& handle, const Config& config, ",
                    slot_guard + f"compat::call<{contract}>(handle, config, {tuple_expr});",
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
                if index in guards:
                    failure = ('return false;' if method == "can" else
                               'throw std::invalid_argument("unsupported legacy tensor layout");')
                    body = f"if (!native_qualification::{guards[index]}({values})) {failure} {body}"
                if forwarding is not None:
                    leading = {"make": "config, ", "can": "config, ", "call": "handle, config, ",
                               "invoke": "op, handle, "}.get(method, "")
                    redirect = f"return Binding<{cls}>::{method}({leading}{ordered});"
                    body = redirect
                definitions.append(
                    f"{returns} Binding<{cls}>::{method}({prefix}{plain_params}) {{ {body} }}"
                )
            if index >= frozen_count:
                # Extensions are registered by their owning package only.
                continue
            registrations.append(
                f'    add_overload<{cls}, Concrete, {contract}>(registry, "{cls}", id, device, slot, qualification...);'
            )
            fixed_overloads.append(
                f"fixed_import::describe_overload<{cls}, Concrete, {contract}, PhysicalId, DeviceType, Slot>()"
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
            if index in by_index:
                mapped, projection = by_index[index]
                mapping = mapped["mapping"]
                if projection["execution"] == "legacy_unsupported":
                    catalog[-1]["legacy_unsupported"] = projection["reason"]
                    if mapping.get("declaration_only"):
                        catalog[-1]["declaration_only"] = True
                    continue
                catalog[-1]["canonical_contract"] = {
                    **mapping["contract"],
                    "hash": mapped["hash"],
                }
                catalog[-1]["compatibility_mapping"] = {
                    "source": mapped["path"],
                    "version": mapping["version"],
                    "hash": mapped["mapping_hash"],
                    "projection": projection,
                    "provider_qualification": mapping["provider_qualification"],
                    **({"projection_slot": mapping["default_implementation_index"]} if projection_maps else
                       {"physical_provider_identity": "shared native base ID; distinct typed view IDs"}),
                }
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
  using OwnerInterface = Operator<{cls}>;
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
        for prepare_index, mapped in preparations:
            mapping = mapped["native"]
            projection = mapping["overloads"][mapping["canonical_prepare_overload"]]
            expressions = {
                argument: "args." + field
                for field, argument in projection["canonical_arguments"].items()
                if isinstance(argument, str)
            }
            expressions.update({
                argument: "args." + field
                for argument, field in projection.get("metadata_arguments", {}).items()
            })
            expressions.update({
                argument: "args." + field
                for field, argument in projection.get("canonical_invocation", {}).items()
            })
            fixed_definitions = ""
            for index, arg in enumerate(projection["arguments"]):
                if arg["name"] in projection.get("fixed_arguments", {}):
                    variable = f"fixed_{index}"
                    fixed_definitions += f"static const {arg['type']} {variable} = std::nullopt; "
                    expressions[arg["name"]] = variable
            converted_arguments = set(projection.get("derived_arguments", {}))
            for field, source in projection["canonical_arguments"].items():
                if isinstance(source, dict):
                    inputs = ", ".join("args." + name for name in source["inputs"])
                    argument = source["argument"]
                    expressions[argument] = f"{source['native_conversion']}({inputs})"
                    converted_arguments.add(argument)
            for argument, source in projection.get("derived_arguments", {}).items():
                inputs = ", ".join("args." + field for field in source["inputs"])
                expressions[argument] = f"{source['symbol']}({inputs})"
            for field, source in projection["canonical_attributes"].items():
                if "literal" in source:
                    # The legacy constructor has no argument for this attribute.
                    continue
                expression = "attrs." + field
                if "native_conversion" in source:
                    expression = f"{source['native_conversion']}({expression})"
                    converted_arguments.add(source["argument"])
                expressions[source["argument"]] = expression
            parameters = ", ".join(
                expressions[arg["name"]] for arg in projection["arguments"]
            )
            canonical_name = mapped["spec"]["cpp_name"]
            mapping_name = (cls if canonical_name == cls else cls + "To" + canonical_name) + "CanonicalMapping"
            attr_parameter = "attrs" if mapped["spec"]["attributes"] else "/*attrs*/"
            argument_body = f"{{ {fixed_definitions}return {{{parameters}}}; }}"
            argument_signature = f"arguments(const Contract::Args& args, const Contract::Attrs& {attr_parameter})"
            if converted_arguments:
                # Derived metadata tensors and converted attributes are
                # temporaries. Own them while retaining borrowed user tensors
                # and unchanged attributes.
                types = ", ".join(
                    arg["type"] if arg["name"] in converted_arguments
                    else f"const {arg['type']}&"
                    for arg in projection["arguments"]
                )
                argument_type = f"std::tuple<{types}>"
                argument_declaration = f"static INFINIOPS_API {argument_type} {argument_signature};"
                canonical_definitions.append(
                    f"{argument_type} {mapping_name}::{argument_signature} {argument_body}"
                )
            else:
                argument_declaration = f"static Invocation::Args {argument_signature} {argument_body}"
            qualification_args = ", ".join(
                ["ctx"]
                + ["args." + field["name"] for field in mapped["spec"]["tensors"]]
                + ["attrs." + field["name"] for field in mapped["spec"]["attributes"]
                   if "literal" not in projection["canonical_attributes"].get(field["name"], {})]
            )
            config_declaration, config_definition = "", ""
            native_config = mapping["provider_qualification"].get("native_config")
            if native_config is not None:
                config_type = native_config["type"]
                config_args = ", ".join("attrs." + name for name in native_config["attributes"])
                config_declaration = f"\n  static INFINIOPS_API {config_type} config(const Contract::Attrs& attrs);"
                config_definition = (
                    f"\n{config_type} {mapping_name}::config(const Contract::Attrs& attrs) {{ "
                    f"return {native_config['symbol']}({config_args}); }}"
                )
            fragments.append(f"""struct {mapping_name} {{
  using Contract = contracts::{mapped["spec"]["cpp_name"]};
  using Invocation = {cls}Overload{prepare_index};
  inline static constexpr std::size_t default_implementation_index = {mapping["default_implementation_index"]};
  {argument_declaration}
  static INFINIOPS_API Support supports(const Context& ctx, const Contract::Args& args, const Contract::Attrs& attrs);{config_declaration}
}};""")
            fixed_checks = "".join(
                f'if (attrs.{field} != Contract::Attrs{{}}.{field}) '
                f'return Support::No("attribute is fixed by the compatibility mapping: {field}"); '
                for field, source in projection["canonical_attributes"].items() if "literal" in source
            )
            canonical_definitions.append(
                f"Support {mapping_name}::supports(const Context& ctx, "
                f"const Contract::Args& args, const Contract::Attrs& {attr_parameter}) {{ "
                f"{fixed_checks}return {mapping['provider_qualification']['symbol']}({qualification_args}); }}{config_definition}"
            )
            registrations.append(
                f"    add_canonical_native_view<{cls}, Concrete, {mapping_name}"
                + (", true" if mapping["provider_qualification"].get("check_native_support") else "")
                + ">(registry, id, device, slot, canonical_qualification(qualification)...);"
            )
        automatic = (
            "true" if re.search(r"kAutomaticDefault\s*=\s*true", raw + members.get(f"base/{name}.h", "")) else "false"
        )
        slot_literal = "".join(
            f"  inline static constexpr std::size_t fixed_{device.lower()}_slot = {slot};\n"
            for device, slot in class_slots.items() if type(slot) is int
        )
        fixed_registration = ""
        if fixed_overloads and not canonical_definitions:
            fixed_registration = (
                "  template<class Concrete, class PhysicalId, Device::Type DeviceType, std::size_t Slot>\n"
                "  static constexpr auto fixed_pinned_routes() {\n"
                + "    return std::tuple_cat(\n        "
                + ",\n        ".join(fixed_overloads)
                + ");\n  }"
            )
        fragments.append(f"""template<> struct Binding<{cls}> {{
{slot_literal}  static INFINIOPS_API std::vector<std::size_t> indices(const Device::Type& device);
  static INFINIOPS_API Config default_config(const Device::Type& device);
  template<class Concrete, class... QualificationArgs> static void add(sdk::Registry& registry, const std::string& id, Device::Type device, std::size_t slot, QualificationArgs... qualification) {{
{chr(10).join(registrations)}
  }}
{fixed_registration}
{chr(10).join(methods)}
}};""")
        bridge_private_includes = "".join(line + "\n" for line in private_includes)
        bridge_canonical_definition = "".join(definition + "\n" for definition in canonical_definitions)
        default_config_argument = "const Device::Type& device"
        default_config_body = f'''  if (!compat::device_enabled(device)) throw std::invalid_argument("operator device is not enabled");
  // The assembly owns one immutable Registry. Copy only its default indices.
  static const auto defaults = compat::frozen_legacy_default_slots(sdk::global_registry(), "{cls}");
  const auto slot = defaults[static_cast<std::size_t>(device)];
  if (!slot) throw std::invalid_argument("operator has no active implementation for this device");
  return Config::ProductDefault({automatic} ? Config::kAutomaticImplementation : *slot);'''
        explicit_devices = [device for device, slot in class_slots.items() if type(slot) is int]
        if explicit_devices and len(explicit_devices) == len(class_slots):
            # The frozen installed public wrapper requires an explicit slot,
            # even though its by-value dispatch export reports an active one.
            default_config_argument = "const Device::Type&"
            default_config_body = "  std::abort();"
        elif explicit_devices:
            explicit = " || ".join(f"device == Device::Type::k{device}" for device in explicit_devices)
            default_config_body = f"  if ({explicit}) std::abort();\n" + default_config_body
        if class_slots:
            bridge_private_includes += "#include <cstdlib>\n"
        bridges[
            f"compat_{name}.cc"
        ] = f'''// Generated compatibility bridge; compiled once by the SDK.
#include <infini/ops/compat/generated.h>
{bridge_private_includes}namespace infini::ops::compat {{
template<> INFINIOPS_API std::atomic<std::size_t> CacheEpoch<{cls}>::value{{0}};
std::vector<std::size_t> Binding<{cls}>::indices(const Device::Type& device) {{
  return compat::LegacyRegistry::indices(sdk::global_registry(), "{cls}", device);
}}
Config Binding<{cls}>::default_config({default_config_argument}) {{
{default_config_body}
}}
{chr(10).join(definitions)}
{bridge_canonical_definition}}}
'''
    if additions:
        from typed_additions import emit
        emit(additions, normalized, signatures, unique_object, included, fragments, bridges)
        for addition in additions:
            header = f"base/{addition.stem}.h"
            if header in copied:
                raise ValueError(f"addition shadows a frozen header: {header}")
            write_changed(output / header, "#pragma once\n#include <infini/ops/compat/generated.h>\n")
            copied.add(header)
    target = output / "infini/ops/compat/generated.h"
    target.parent.mkdir(parents=True, exist_ok=True)
    # The original installed umbrella is also a public include path. Keep it
    # as a forwarding header, without a second set of operator declarations.
    umbrella = "infini/operator_call_instantiations.h"
    write_changed(output / umbrella,
                  "#pragma once\n#include <infini/ops/compat/generated.h>\n")
    copied.add(umbrella)
    configuration = configuration_code(class_names, cache_schema["configurations"])
    write_changed(
        target,
        "#pragma once\n#include <variant>\n#include <utility>\n"
        "#include <infini/ops/compat/fixed_import.h>\n"
        + ("#include <infini/ops/compat/canonical_provider.h>\n" if mappings and not projection_maps else "")
        + "\n".join(included)
        + "\nnamespace infini::ops::compat {\n"
        + "\n".join(configuration)
        + "\n"
        + "\n".join(fragments)
        + "\n}\n"
        + "#ifdef INFINIOPS_PRIVATE_PROJECTIONS\n#include INFINIOPS_PRIVATE_PROJECTIONS\n#endif\n",
    )
    # Compatibility mode is always set by the configured SDK's build_config.h.
    # Remove the earlier generated marker so ON/OFF installs cannot inherit it.
    (target.parent / "enabled.h").unlink(missing_ok=True)
    write_changed(output / "compat-catalog.json", json.dumps(catalog, indent=2) + "\n")
    write_bridges(output, bridges)
    update_header_ownership(output, copied)
    return catalog


def mapped_entries(source, manifest, mappings):
    """Project an ordered public surface from the existing native capability lock."""
    capabilities = json.loads(manifest.read_text(encoding="utf-8"), object_pairs_hook=unique_object)["capabilities"]
    classes = {}
    for path in mappings:
        mapping = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
        digest = mapping["frozen_header_sha256"]
        name = mapping["public_class"]
        if classes.setdefault(digest, name) != name:
            raise ValueError(f"conflicting classes for frozen header: {path}")
    entries = []
    seen = set()
    for row in capabilities:
        op = row["operator"]
        if not re.fullmatch(r"[a-z][a-z_0-9]*", op) or op in seen:
            raise ValueError(f"invalid or duplicate capability: {op}")
        seen.add(op)
        header = source / "src/base" / (op + ".h")
        raw = header.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest not in classes:
            raise ValueError(f"missing mapping for frozen capability: {op}")
        names = re.findall(r"class\s+(\w+)\s*:\s*public\s+Operator\s*<", raw.decode("utf-8"))
        if names != [classes.pop(digest)]:
            raise ValueError(f"mapped class does not match frozen declaration: {op}")
        entries.append({"operator": op, "class_name": names[0]})
    if classes or not entries:
        raise ValueError("mapping and capability sets disagree")
    return entries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(fromfile_prefix_chars="@")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, action="append", default=[])
    parser.add_argument("--mapped-inventory", type=Path, metavar="SOURCE_MANIFEST")
    parser.add_argument("--mapping-root", type=Path, help="Mapping inputs for inventory-only consumers")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--operators", nargs="*")
    parser.add_argument("--provider-root", type=Path)
    parser.add_argument("--contract-catalog", type=Path, nargs="*", default=[])
    parser.add_argument("--compatibility-map", type=Path, nargs="*", default=[])
    parser.add_argument("--projection-map", type=Path, nargs="+", default=[])
    parser.add_argument("--additional-source", type=Path)
    parser.add_argument("--declaration-overrides", type=Path)
    parser.add_argument("--fixed-cpu-slots", type=Path)
    parser.add_argument("--fixed-device-slots", nargs=2, action="append", default=[],
                        metavar=("DEVICE", "MANIFEST"))
    parser.add_argument("--extensions", type=Path)
    parser.add_argument("--public-members", type=Path, nargs="+", default=[])
    parser.add_argument("--typed-additions", type=Path, nargs="+", default=[])
    options = parser.parse_args()
    fixed_device_slots = {}
    for device, manifest in options.fixed_device_slots:
        if device in fixed_device_slots:
            parser.error(f"duplicate fixed-slot device: {device}")
        fixed_device_slots[device] = json.loads(
            Path(manifest).read_text(encoding="utf-8"), object_pairs_hook=unique_object
        )
    if not options.inventory and not options.mapped_inventory:
        parser.error("expected --inventory or --mapped-inventory")
    if options.mapping_root and (not options.mapped_inventory or options.compatibility_map):
        parser.error("--mapping-root is only for declaration-only inventory projection")
    entries = []
    if options.mapped_inventory:
        mappings = (sorted(options.mapping_root.rglob("*.json")) if options.mapping_root
                    else options.compatibility_map)
        entries = mapped_entries(options.source, options.mapped_inventory, mappings)
    entries += [
        entry
        for inventory in options.inventory
        for entry in json.loads(inventory.read_text(encoding="utf-8"))["profile"]["entries"]
    ]
    if options.operators:
        entries = [e for e in entries if e["class_name"] in options.operators]
        if len(entries) != len(options.operators):
            raise ValueError("unknown or duplicate requested operator")
    generate(
        options.source,
        entries,
        options.output,
        options.provider_root,
        options.contract_catalog,
        options.compatibility_map,
        options.additional_source,
        (json.loads(options.fixed_cpu_slots.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
         if options.fixed_cpu_slots else None),
        options.declaration_overrides,
        fixed_device_slots,
        options.extensions,
        options.typed_additions,
        options.public_members,
        options.projection_map,
    )
