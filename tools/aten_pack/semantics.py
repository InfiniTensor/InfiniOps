"""Portable operand roles for functional ATen schemas, independent of fixture values."""
import copy
import re

# Only outputs for which the ATen schema permits an empty result. The caller
# still supplies a typed destination. Results checks its exact shape before copy.
_EMPTY = {
    "_unique2": ("out1", "out2"),
    "unique_consecutive": ("out1", "out2"),
    "unique_dim": ("out1", "out2"),
    "unique_dim_consecutive": ("out1", "out2"),
    "linalg_qr": ("out0",),
    "masked_select": ("out0",),
    "where": ("out0",),
    "repeat_interleave": ("out0",),
}


def _required(spec, schema):
    # Offline regeneration need not load the target Torch. ATen prints the
    # identifier after its type and a literal '=' only if a default exists.
    arguments = schema.partition("(")[2].rsplit(") ->", 1)[0]
    names = {}
    for match in re.finditer(r"\s([a-zA-Z_]\w*)\s*(?=([=,]|$))", arguments):
        names["param_" + match[1]] = match[2] != "="
    return [a["name"] for a in spec["attributes"] if names.get(a["name"])]


def _boundary_cases(suite, symbol):
    """Exercise disabled auxiliary results and zero-length dynamic materialization."""
    base = next(c for c in suite["cases"] if "expect_reject" not in c)
    case = copy.deepcopy(base)
    case["name"] = "empty_materialization"
    if any(c["name"] in (case["name"], "invalid_distribution") for c in suite["cases"]):
        return
    if symbol in ("multinomial", "random", "rrelu_with_noise_functional", "normal"):
        attrs = case["attributes"]
        if symbol == "multinomial":
            attrs["param_num_samples"] = 0
        elif symbol == "random":
            attrs["param_to"] = attrs.get("param_from", 0)
        elif symbol == "rrelu_with_noise_functional":
            attrs["param_lower"] = attrs["param_upper"] + 1
        elif "param_std" in attrs:
            attrs["param_std"] = -1.0
        else:
            return
        case.update(name="invalid_distribution", expect_reject="contract")
        for key, value in case.items():
            if key.startswith("out"):
                value["expected"] = value["values"][:]
        suite["cases"].append(case)
        return
    if symbol in ("_unique2", "unique_consecutive"):
        attrs = case["attributes"]
        if attrs.get("param_dim") is not None:
            return
        attrs.update(param_return_inverse=False, param_return_counts=False)
        empty = [case["out1"], case["out2"]]
    elif symbol in ("where", "masked_select", "repeat_interleave"):
        key = {"where": "input_condition", "masked_select": "input_mask",
               "repeat_interleave": "input_repeats"}[symbol]
        if key not in case or case[key] is None:
            return
        case[key]["values"] = [0] * len(case[key]["values"])
        if case["attributes"].get("param_output_size") is not None:
            case["attributes"]["param_output_size"] = 0
        out = case["out0"]
        empty = out if isinstance(out, list) else [out]
    else:
        return
    for t in empty:
        t.update(shape=[0], values=[], expected=[])
        t.pop("strides", None)
    suite["cases"].append(case)


def upgrade(spec, schema, header, suite=None):
    """Emit explicit roles for a fresh capture or an archived dense trial."""
    symbol = schema.split("(", 1)[0].split(".", 1)[0].removeprefix("aten::")
    roles = spec.setdefault("functional", {})
    roles.setdefault("required", _required(spec, schema))
    for attr in spec["attributes"]:
        if attr["name"] in roles["required"]:
            attr.pop("default", None)
    outputs = [f["write"] for f in spec["signature"] if "write" in f]
    if not any(f.get("read") in ("cotangents", "grad_output") for f in spec["signature"]):
        allowed = _EMPTY.get(symbol, ())
        if symbol == "where" and "Tensor[] " not in schema and not schema.endswith("Tensor[]"):
            allowed = ()
        if symbol == "repeat_interleave" and "input_self" in {f.get("read") for f in spec["signature"]}:
            allowed = ()
        for key in allowed:
            if key in outputs:
                header = header.replace(f"f.write(a.{key});", f"f.write_optional_empty(a.{key});")
        if (allowed or "Generator?" in schema) and suite is not None:
            _boundary_cases(suite, symbol)
    roles["empty_outputs"] = [name for name in outputs if f"f.write_optional_empty(a.{name});" in header]
    if roles["empty_outputs"]:
        spec["limits"] = spec["limits"].replace("Nonempty dense disjoint destinations.",
            "Dense disjoint destinations. Only declared slots allow empty results.")
    # Archived captures have explicit representation guards in the header.
    # Never infer representation from display names, sample shapes or prose.
    for mode, field in (("complex_inputs", "read"), ("complex_outputs", "write")):
        roles.setdefault(mode, [f[field] for f in spec["signature"]
                                if field in f and f"a.{f[field]}.ndim() - 1) != 2" in header])
    if symbol == "stft" and not roles["complex_outputs"]:
        for attr in spec["attributes"]:
            if attr["name"] == "param_return_complex" and "default" in attr:
                attr["default"] = False
    roles["uses_rng"] = "Generator?" in schema and "cotangents" not in {
        f.get("read") for f in spec["signature"]}
    return header


def auxiliary_checks(symbol):
    """Only requested distinct auxiliaries are ATen results with defined values.

    A disabled, validated [0] slot needs no copy. Some dimension-wise schemas
    also permit a full-sized destination, which still needs a checked copy.
    """
    if symbol not in ("aten::_unique2", "aten::unique_consecutive"):
        return {}
    result = {}
    for i, flag in enumerate(("return_inverse", "return_counts"), start=1):
        slot = f"a.out{i}"
        check = f"r.check({slot}, s.at({i}));"
        result[check] = (f"if (v.param_{flag} || {slot}.ndim() != 1 || {slot}.size(0) != 0) "
                         f"{{ {check} }}")
    return result


def refresh_auxiliaries(root, name, schema):
    """Re-emit only the generated result statements of an archived trial."""
    symbol = schema.partition("(")[0]
    checks = auxiliary_checks(symbol)
    if not checks:
        return
    impl = "".join(w.capitalize() for w in name.split("_"))
    pattern = re.compile(r"struct Impl" + impl + r" : Kernel<contracts::" + impl + r"> \{.*?\n\};", re.S)
    for path in (root / "providers").rglob("*.cc"):
        source = path.read_text()
        match = pattern.search(source)
        if not match:
            continue
        body = match[0]
        for check, replacement in checks.items():
            if replacement in body:
                continue
            if body.count(check) != 1:
                raise ValueError("unexpected generated output binding for " + name)
            body = body.replace(check, replacement)
        path.write_text(source[:match.start()] + body + source[match.end():])
        return
    raise ValueError("missing generated provider for " + name)
