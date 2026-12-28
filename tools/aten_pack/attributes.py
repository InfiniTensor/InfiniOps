"""Encode non-tensor ATen arguments into portable, owned contract attributes.

No SDK ordinal, device identifier, or example-specific constant enters the ABI.
All emitted C++ references contract fields or the destination's device.
"""

import re

if __package__ and "." in __package__:
    from ..generate_contracts import attribute_literal
else:
    from generate_contracts import attribute_literal

# Keep the dtype name in the contract. ATen resolves the corresponding enum
# when compiling against the target SDK. Do not assume enum ordinals match.
_DTYPES = {
    "bool": "Bool",
    "uint8": "Byte",
    "int8": "Char",
    "int16": "Short",
    "int32": "Int",
    "int64": "Long",
    "float16": "Half",
    "bfloat16": "BFloat16",
    "float32": "Float",
    "float64": "Double",
}
_FIELDS = {
    "str": ("std::string", ""),
    "ScalarType": ("std::string", "float32"),
    "List[number]": ("std::vector<double>", []),
    "List[float]": ("std::vector<double>", []),
    "List[bool]": ("std::vector<bool>", []),
    "bool": ("bool", False),
}
SUPPORTED = set(_FIELDS) | {"Device"} | {f"Optional[{kind}]" for kind in (*_FIELDS, "Device")}


def _dtype_name(value):
    if isinstance(value, dict) and set(value) == {"torch"}:
        value = value["torch"]
    if value is None:
        return None
    spelling = str(value).removeprefix("torch.")
    if spelling not in _DTYPES:
        raise ValueError(f"unrepresentable dtype: {value}")
    return spelling


def _boxed(key, kind, optional, length):
    field = f"v.{key}"
    if kind in ("str", "bool"):
        return f"c10::IValue({field})"
    lines = ["[&]() -> c10::IValue {"]
    if optional:
        lines.append(f"if (!{field}) return c10::IValue();")
        field = "*" + field
    lines.append(f"const auto &value = {field};")
    if kind == "ScalarType":
        for name, enum in _DTYPES.items():
            lines.append(f'if (value == "{name}") return c10::IValue(c10::ScalarType::{enum});')
        lines.append('throw std::invalid_argument("unsupported dtype");')
    else:
        if length is not None:
            lines.append(f'TORCH_CHECK(value.size() == {length}, "invalid {key} length");')
        scalar = {"List[bool]": "Bool", "List[number]": "Number", "List[float]": "Float"}[kind]
        # Scalar[] is a list of Numbers, not float[]. Distinguish its element
        # type even for empty lists. Materialize vector<bool> proxy values.
        element = "bool" if kind == "List[bool]" else "double"
        lines.extend(
            [
                f"c10::impl::GenericList items(c10::{scalar}Type::get());",
                "items.reserve(value.size());",
                f"for ({element} item : value) items.emplace_back(item);",
                "return c10::IValue(std::move(items));",
            ]
        )
    lines.append("}()")
    return " ".join(lines)


def encode(arg, value, supplied):
    """Return (contract field or None, stored value, boxed expression, replay value)."""
    kind = str(arg.real_type)
    optional = kind.startswith("Optional[")
    if optional:
        kind = kind[9:-1]
    if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", arg.name):
        raise ValueError("invalid attribute identifier")
    if not supplied:
        if not arg.has_default_value():
            raise ValueError(f"missing required attribute {arg.name}")
        value = arg.default_value
    if value is None and not optional:
        raise ValueError("nonoptional argument cannot be null")
    if kind == "Device":
        import torch

        # Fixtures run on CPU. Execution instead binds the actual destination
        # device, including its index. Never forward a fixture's CPU placement.
        if isinstance(value, dict) and set(value) == {"torch"}:
            value = value["torch"]
        if value is not None and str(value) not in {"cpu", "cpu:0"}:
            raise ValueError("device must match CPU fixture placement")
        return None, None, "view(a.out0).device()", torch.device("cpu")
    if kind not in _FIELDS:
        raise ValueError(f"unsupported argument type {kind}")
    typ, default = _FIELDS[kind]
    if optional:
        typ = f"std::optional<{typ}>"
        default = None
    if arg.has_default_value():
        default = arg.default_value
    length = arg.N
    decoded = value
    if kind == "ScalarType":
        import torch

        value = _dtype_name(value)
        if isinstance(default, int):
            # torchgen renders some ScalarType defaults as an SDK-local int.
            # Leave such defaults to the caller's exact-schema default handling.
            raise ValueError("nonportable ScalarType default")
        default = _dtype_name(default)
        decoded = getattr(torch, value) if value is not None else None
    elif kind.startswith("List["):
        if length is not None and not optional and not arg.has_default_value():
            default = [False if kind == "List[bool]" else 0.0] * length
        if value is not None:
            if not isinstance(value, (list, tuple)) or (length is not None and len(value) != length):
                raise ValueError(f"invalid {arg.name} length")
            value = list(value)
            if kind != "List[bool]":
                if any(type(t) not in (int, float) or abs(t) > 2**53 and type(t) is int for t in value):
                    raise ValueError("not a representable numeric list")
                value = [float(t) for t in value]
            decoded = value
    key = "param_" + arg.name
    attribute_literal(typ, value)
    attribute_literal(typ, default)
    attr = {"name": key, "type": typ, "default": default}
    return attr, value, _boxed(key, kind, optional, length), decoded
