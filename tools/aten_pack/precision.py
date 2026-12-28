"""Derive independent low-precision fixtures from a reviewed dense ATen call.

The low-precision CPU operator computes each new reference (including VJPs).
This tests the binding against the upstream kernel, not mathematical accuracy
of the upstream kernel. Device eligibility requires separate qualification.
"""
import copy
import math

import torch

DTYPES = ("float16", "bfloat16")
_TENSORS = {"Tensor", "Optional[Tensor]", "List[Tensor]"}
_FLOATS = {"float32", "float64", *DTYPES}
# These are tolerance tensors, quantization parameters or saved accumulators,
# not data to be quantized. Preserve their original precision.
_AUXILIARY = {"atol", "rtol", "scale", "zero_point", "running_min", "running_max", "saved_norms"}


def inputs(op, sample, dtype):
    """Return packed [args, kwargs] with only floating data tensors quantized."""
    if dtype not in DTYPES:
        raise ValueError("unsupported precision")
    args, kwargs = copy.deepcopy(sample[0])
    converted = False
    for i, arg in enumerate(op.arguments):
        if arg.alias_info and arg.alias_info.is_write:
            raise ValueError("mutable schema")
        if str(arg.type) not in _TENSORS or arg.name in _AUXILIARY:
            continue
        value = args[i] if i < len(args) else kwargs.get(arg.name)
        for t in value if isinstance(value, list) else [value]:
            if t is None or t["dtype"] not in _FLOATS:
                continue
            if t["dtype"] in DTYPES:
                raise ValueError("already low precision")
            x = torch.tensor(t["values"], dtype=getattr(torch, t["dtype"]), device="cpu")
            y = x.to(getattr(torch, dtype))
            if not torch.isfinite(y).all():
                raise ValueError("input overflow")
            if ((x != 0) & (y == 0)).any():
                raise ValueError("input underflow")
            t.update(dtype=dtype, values=y.tolist())
            converted = True
    if not converted:
        raise ValueError("no floating data input")
    return [args, kwargs]


def _outputs(field, original, case):
    """Keep exact index/mask checks and limit low-precision absolute error."""
    key = field["write"]
    before, after = original[key], case[key]
    if not field.get("list"):
        before, after = [before], [after]
    if len(before) != len(after):
        raise ValueError("output count changed")
    for ref, result in zip(before, after):
        if ref["shape"] != result["shape"]:
            raise ValueError("output shape changed")
        dtype = result["dtype"]
        if ref["dtype"] != dtype and not (ref["dtype"] in _FLOATS and dtype in _FLOATS):
            raise ValueError("non-floating result type changed")
        if dtype in DTYPES:
            # The shared suite exposes one absolute tolerance per tensor.
            # Use at most one ULP at unit scale. Tighten for small tensors
            # so that e.g. zero cannot stand in for a tiny nonzero result.
            peak = max(map(abs, result["expected"]))
            exponent = min(0, math.frexp(peak)[1] - 1)
            result["atol"] = math.ldexp(torch.finfo(getattr(torch, dtype)).eps, exponent) if peak else 0


def augment(name, op, sample, spec, suite, *, backward=False, lower, dtypes=DTYPES):
    """Append only independently replayable cases. Return per-precision status."""
    report = {}
    for dtype in dtypes:
        case_name = "dense_" + dtype
        if any(c["name"] == case_name for c in suite["cases"]):
            report[dtype] = "already present"
            continue
        state = torch.get_rng_state()
        try:
            args = inputs(op, sample, dtype)
            candidate, tests, *_ = lower(name, op, [args, None], backward=backward)
            if not torch.equal(state, torch.get_rng_state()):
                raise ValueError("RNG dependency")
            if candidate != dict(spec, dtypes=candidate["dtypes"]) or dtype not in candidate["dtypes"]:
                raise ValueError("typed contract changed")
            original, case = suite["cases"][0], tests["cases"][0]
            if original["attributes"] != case["attributes"]:
                raise ValueError("attributes changed")
            for field in spec["signature"]:
                if "write" in field:
                    _outputs(field, original, case)
        except (RuntimeError, ValueError, TypeError, OverflowError, AssertionError,
                AttributeError, IndexError, KeyError) as exc:
            report[dtype] = (str(exc).strip() or type(exc).__name__).splitlines()[0][:160]
            continue
        finally:
            if not torch.equal(state, torch.get_rng_state()):
                torch.set_rng_state(state)
        case["name"] = case_name
        suite["cases"].append(case)
        spec["dtypes"] = sorted(set(spec["dtypes"]) | set(candidate["dtypes"]))
        report[dtype] = "added"
    return report
