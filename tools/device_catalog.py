"""Canonical runtime device identities shared by code generators."""
import json
from pathlib import Path
import re

def load_catalog(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"schema", "devices"} or type(data["schema"]) is not int or data["schema"] != 1 or not isinstance(data["devices"], list) or not data["devices"]:
        raise ValueError("invalid device catalog")
    names, enums, aliases = {}, set(), {}
    for entry in data["devices"]:
        if not isinstance(entry, dict) or set(entry) != {"name", "enum", "aliases"}:
            raise ValueError("invalid device entry")
        name, enum, aa = entry["name"], entry["enum"], entry["aliases"]
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name == "any" or name in names:
            raise ValueError("invalid device name")
        if not isinstance(enum, str) or not re.fullmatch(r"k[A-Z][A-Za-z0-9]*", enum) or enum == "kCount" or enum in enums or not isinstance(aa, list):
            raise ValueError("invalid device enum or aliases")
        names[name] = enum
        enums.add(enum)
        for alias in aa:
            if not isinstance(alias, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", alias) or alias == "any" or alias in aliases:
                raise ValueError("invalid device alias")
            aliases[alias] = name
    if set(names) & set(aliases):
        raise ValueError("device alias conflicts with name")
    return names, aliases

_NAMES, _ALIASES = load_catalog(Path(__file__).with_name("device_catalog.json"))

def device_names():
    return tuple(_NAMES)

def canonical_name(name, allow_aliases=False):
    if not isinstance(name, str):
        raise ValueError(f"unknown device: {name}")
    if name in _NAMES:
        return name
    if allow_aliases and name in _ALIASES:
        return _ALIASES[name]
    raise ValueError(f"unknown device: {name}")

def cpp_enum(name):
    return _NAMES[canonical_name(name)]
