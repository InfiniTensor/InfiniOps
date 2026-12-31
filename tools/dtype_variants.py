"""Derive optional typed probes from public goldens.

Only one existing dtype group changes at a time. Shape, attributes, application
data, unrelated tensors and numerical tolerances come from the original case.
The contract validator and provider decide if a derived signature is legal.
"""

import copy
import math
import struct

from generate_suites import INTEGER_WIDTHS, check_tensor


def _entries(spec, case):
    for field in spec["tensors"]:
        value = case[field["name"]]
        for item in value if field.get("list") else (value,):
            if item is not None:
                yield field, item


def _dtype(item):
    return item.get("dtype", "float32")


def fixture_dtypes(spec, cases):
    """Return storage types used by non-rejection fixtures, including tensor lists."""
    return {_dtype(item) for case in cases if not case.get("expect_reject")
            for _, item in _entries(spec, case)}


def _number(value, dtype):
    if dtype in INTEGER_WIDTHS:
        if int(value) != value:
            raise ValueError("fractional integer")
        return int(value)
    if dtype == "float64":
        return float(value)
    if dtype == "float16":
        return struct.unpack(">e", struct.pack(">e", value))[0]
    packed = struct.pack(">f", value)
    if dtype == "bfloat16":
        # Round a binary32 value to nearest, ties to even.
        bits = int.from_bytes(packed, "big")
        packed = ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).to_bytes(4, "big")
    return struct.unpack(">f", packed)[0]


def _map(data, convert):
    if isinstance(data, list):
        return list(map(convert, data))
    return {"count": data["count"], "fill": convert(data["fill"]),
            "updates": [[index, convert(value)] for index, value in data["updates"]]}


def storage_values(data, dtype):
    return _map(data, lambda value: _number(value, dtype))


def _convert(item, dtype, access, domain):
    old = _dtype(item)

    def unchanged(value):
        # Never borrow a golden after changing even one input or state value.
        result = _number(value, dtype)
        if result != value or _number(value, old) != value:
            raise ValueError("input would change")
        return result

    # A signed poison in a write-only buffer may be outside unsigned range.
    # Only replace its initialization. The independent golden, including
    # any padding, must still fit, so unsupported layouts are rejected.
    if access == "write" and dtype.startswith("uint"):
        expected = item["expected"]
        used = set(expected) if isinstance(expected, list) else {
            expected["fill"], *(value for _, value in expected["updates"])}
        poison = next((v for v in range(256) if v not in used), None)
        if poison is None:
            raise ValueError("no distinct unsigned output initializer")
        item["values"] = _map(item["values"], lambda v: poison if v < 0 else unchanged(v))
    else:
        item["values"] = _map(item["values"], unchanged)
    if "expected" in item:
        def reference(value):
            rounded = _number(value, dtype)
            if rounded != value and old not in ("float32", "float64"):
                raise ValueError("already rounded oracle")
            return rounded
        item["expected"] = _map(item["expected"], reference)
    item["dtype"] = dtype
    if dtype in INTEGER_WIDTHS:
        item["storage"] = "integer"
    else:
        item.pop("storage", None)
    check_tensor(item, access != "read", domain)


def _changes_scalar(spec, case, target):
    # Providers may cast a scalar to the storage type before computing.
    for group in ("attributes", "invocation"):
        for field in spec.get(group, ()):
            value = case.get(group, {}).get(field["name"], field.get("default"))
            if value is None or not (isinstance(value, float) or
                                     field.get("type") in ("double", "float", "std::optional<double>",
                                                           "std::optional<float>")):
                continue
            if target in INTEGER_WIDTHS:
                if int(value) != value:
                    return True
            elif _number(value, target) != value:
                return True
    return False


def _groups(items):
    for dtype in sorted({_dtype(item) for _, item in items} - {"bool"}):
        members = [(field, item) for field, item in items if _dtype(item) == dtype]
        names = {field["name"] for field, _ in members}
        yield dtype, names
        # Accumulators, scales and statistics may stay FP32 when the
        # data changes precision. Probe the full-size tensors together.
        if dtype != "float32" or len(names) < 2:
            continue
        if len(members) == len(items) and sum(t["access"] != "read" for t, _ in members) < 2:
            continue
        width = max(math.prod(item["shape"]) for _, item in members)
        primary = {t["name"] for t, item in members if math.prod(item["shape"]) == width}
        if primary != names:
            yield dtype, primary


def _checked_rejection(spec, case, mandatory):
    # A rejected call leaves every output (including padding) untouched.
    # Match the complete fixture, never just its name, dtype or shape.
    if not mandatory:
        return False
    rejected = copy.deepcopy(case)
    rejected.pop("name")
    rejected["expect_reject"] = "contract"
    for field, item in _entries(spec, rejected):
        if field["access"] != "read":
            item["expected"] = item["values"]
    return rejected in mandatory


def additional_cases(spec, cases, *, shared_cases=()):
    """Return named probes for uncovered storage types, never a Cartesian product."""
    positives = [case for case in cases if not case.get("expect_reject") and not case.get("views")]
    domain = spec["dtypes"]
    observed = fixture_dtypes(spec, positives)
    missing = [d for d in domain if d not in observed and d != "bool"]
    if not missing:
        return []

    def rank(case):
        items = [item for _, item in _entries(spec, case)]
        return (any(item.get("strides") for item in items),
                sum(math.prod(item["shape"]) for item in items))

    probes = {}
    names = {case["name"] for case in cases}
    for original in sorted(positives, key=rank):
        items = list(_entries(spec, original))
        if not items or any(0 in item["shape"] or field.get("placement") == "host" or
                            item.get("placement") == "host" for field, item in items):
            continue
        mixed = len({_dtype(item) for _, item in items} - {"bool"}) > 1
        for old, nameset in _groups(items):
            for target in missing:
                key = (tuple(sorted(nameset)), target)
                if key in probes:
                    continue
                # Preserve mixed data/index domains. Integer-only data cannot
                # stand in for real-valued arithmetic with different rounding.
                # A rounded narrow reference cannot certify a wider computation.
                # FP16 and BF16 are not mutually lossless either.
                if old not in INTEGER_WIDTHS and target not in INTEGER_WIDTHS and (
                        target == "float64" or old in ("float16", "bfloat16")):
                    continue
                # Even a small, integral float golden can hide rounding
                # in intermediate values. Require a separate integer fixture.
                if (old in INTEGER_WIDTHS) != (target in INTEGER_WIDTHS):
                    continue
                # A narrow integer oracle may already have wrapped.
                if old in INTEGER_WIDTHS and INTEGER_WIDTHS[target] > INTEGER_WIDTHS[old]:
                    continue
                if mixed and old in INTEGER_WIDTHS and min(INTEGER_WIDTHS[old], INTEGER_WIDTHS[target]) < 32:
                    continue
                case = copy.deepcopy(original)
                try:
                    # In mixed probes, index width is independent of floating scalars.
                    if (not mixed or target not in INTEGER_WIDTHS) and _changes_scalar(spec, original, target):
                        continue
                    for field, item in _entries(spec, case):
                        if field["name"] in nameset and _dtype(item) == old:
                            _convert(item, target, field["access"], domain)
                except (ValueError, OverflowError, struct.error):
                    continue
                name = f"dtype_{old}_to_{target}_{case['name']}"
                while name in names:
                    name += "_"
                names.add(name)
                case["name"] = name
                probes[key] = case
    # Mandatory negative fixtures are already checked by the session runner.
    # Do this after naming all probes so published positive case IDs stay stable.
    mandatory = [{k: v for k, v in c.items() if k != "name"}
                 for c in shared_cases if c.get("expect_reject") == "contract"]
    return [c for c in probes.values() if not _checked_rejection(spec, c, mandatory)]
