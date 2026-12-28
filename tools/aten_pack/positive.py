"""Second mandatory ATen fixture, independent of optional precision probes.

Use the ordinary CPU lowering to compute new goldens. Preserve argument
domains (especially indices, probabilities and factorizations), SDK-specific
reference functions, and the exact original case for paired measurements.
"""
from copy import deepcopy


def _sequence(tensor):
    return tensor if isinstance(tensor, list) else [tensor]


def _negate_gradient(case, signature):
    # For fixed primals, J^T(-v) = -(J^T v). This also covers named
    # derivatives whose value-independent primals are metadata-only.
    key = "cotangents" if "cotangents" in case else "grad_output"
    for t in _sequence(case[key]):
        t["values"] = [-v for v in t["values"]]
    for arg in signature:
        if "write" in arg:
            for t in _sequence(case[arg["write"]]):
                t["expected"] = [-v for v in t["expected"]]


def _factory(attrs):
    for key in ("param_window_length", "param_steps", "param_n", "param_row"):
        if key in attrs:
            attrs[key] += 1
            return
    if "param_size" in attrs:
        attrs["param_size"] = [1, *attrs["param_size"]]
    elif "param_s" in attrs:
        attrs["param_s"] = 1.0 if not attrs["param_s"] else -attrs["param_s"]
    else:
        raise ValueError("factory needs a second reviewed parameter set")


def _vary(op, case, signature):
    attrs = case["attributes"]
    names = [a["read"] for a in signature if "read" in a and case[a["read"]] is not None]
    if not names:
        _factory(attrs)
        return
    # Preserve compressed segment offsets, LU pivots, QR reflectors and
    # saved primals when a free operand is available.
    key = next((k for k in ("input_grad", "input_grad_output", "input_dx",
                            "input_B", "input_col_indices") if k in names), names[0])
    tensor = _sequence(case[key])[0]
    x = tensor["values"]
    if op.name == "aten::_convert_indices_from_coo_to_csr":
        # Include leading empty segments and maintain sorted, in-range rows.
        y = sorted(attrs["param_size"] - 1 - i for i in x)
    elif op.name == "aten::random":
        # A singleton integer range is deterministic on every device.
        tensor["shape"] = [2, *tensor["shape"]]
        y = x * 2
    elif op.name in ("aten::bernoulli", "aten::multinomial"):
        y = list(reversed(x)) if x != x[::-1] else [1 - i for i in x]
    elif op.name in ("aten::angle", "aten::signbit"):
        y = [-v for v in x]
    elif op.name in ("aten::mvlgamma", "aten::special_zeta", "aten::ctc_loss"):
        # Permuting values preserves each scalar domain and log normalization.
        y = x[::-1]
    elif tensor["dtype"] == "bool":
        y = [1 - v for v in x]
    elif tensor["dtype"].startswith(("float", "bfloat")) and key != "input_n":
        # Binary rescaling preserves symmetry, triangular structure, positive
        # definiteness and zero patterns. Keep all integer indices intact.
        y = [v * .5 for v in x] if any(x) else [.5] * len(x)
    else:
        # Keep categorical labels, shift counts and repeat totals in range.
        y = x[1:] + x[:1]
        if x == y:
            y = [0 if x[0] else 1] + x[1:]
    tensor["values"] = y


def _sample(op, case):
    # The lowerer binds names first, then rebuilds positional arguments in
    # schema order. Leave unexposed defaults (e.g. device) to that lowerer.
    named = {}
    for arg in op.arguments:
        key = "input_" + arg.name
        param = "param_" + arg.name
        if key in case:
            named[arg.name] = case[key]
        elif param in case["attributes"]:
            named[arg.name] = case["attributes"][param]
        elif not arg.has_default_value():
            raise ValueError(f"missing {arg.name}")
    return [[], named], None


def augment(name, op, spec, suite, replay, *, precision=(), mutation=None):
    """Append a distinct baseline positive, never substituting an optional dtype probe."""
    probes = {"dense_" + dtype for dtype in precision}
    examples = [c for c in suite["cases"] if "expect_reject" not in c and c["name"] not in probes]
    if len(examples) >= 2:
        return False
    if not examples:
        raise ValueError(f"{name}: no mandatory positive available")
    first = examples[0]
    case = deepcopy(first)
    signature = spec["signature"]
    if "cotangents" in case or "grad_output" in case:
        _negate_gradient(case, signature)
    elif "self" in case:
        if mutation is None:
            raise ValueError(f"{name}: expected a reviewed mutation reference")
        case = mutation(op, first["self"]["dtype"])
    else:
        _vary(op, case, signature)
        candidate, tests, *_ = replay(name, op, _sample(op, case))
        if (candidate["signature"] != signature or candidate["attributes"] != spec["attributes"]
                or not set(candidate["dtypes"]).issubset(spec["dtypes"])):
            raise ValueError(f"{name}: alternate sample changed the typed contract")
        case = tests["cases"][0]
    reads = [f["read"] for f in signature if "read" in f]
    same_self = "self" not in case or case["self"]["values"] == first["self"]["values"]
    if same_self and all(case[k] == first[k] for k in [*reads, "attributes"]):
        raise ValueError(f"{name}: alternate inputs unchanged")
    # Across SDKs, FP32 spacing alone can exceed the absolute tolerance.
    # Bound the extra error at each reference element, never at tensor peak.
    for field in signature:
        if "write" in field:
            for out in _sequence(case[field["write"]]):
                if out is not None and out["dtype"] == "float32" and out.get("atol", 0) > 0:
                    out["rtol"] = 1e-6
    case["name"] = "alternate"
    cases = suite["cases"]
    position = next((i for i, c in enumerate(cases) if c["name"] in probes), len(cases))
    cases.insert(position, case)
    return True
