"""Lower reviewed pointwise mutations without inventing out/copy semantics."""
from copy import deepcopy
from pathlib import Path
import json

import torch

from aten_pack import attributes, fixtures
from aten_pack.generate import tensor_case, RULE_DTYPES


def catalogue():
    return json.loads(Path(__file__).with_name("pointwise.json").read_text())


def validate_schema(op):
    def writes(arg):
        return bool(arg.alias_info and arg.alias_info.is_write)

    if (not op.name.startswith("aten::") or not op.name.endswith("_") or
            len(op.returns) != 1 or not op.arguments or
            op.arguments[0].name != "self" or str(op.arguments[0].type) != "Tensor" or
            not writes(op.arguments[0]) or any(writes(arg) for arg in op.arguments[1:]) or
            not writes(op.returns[0]) or str(op.returns[0].type) != "Tensor" or
            op.returns[0].alias_info.after_set != op.arguments[0].alias_info.after_set):
        raise ValueError("expected a single mutable self, also returned by alias")
    if any(str(a.type) not in ("Tensor", "number", "Optional[str]") for a in op.arguments):
        raise ValueError("unreviewed argument type")


def arguments(op, dtype, broadcast):
    # Probe every dtype on the reference CPU. No target-specific dispatch rule.
    values = {}
    for i, arg in enumerate(op.arguments):
        if str(arg.type) == "Tensor":
            raw = [[-1, 3], [4, 2]] if i == 0 else [[2, 1], [1, 3]]
            values[arg.name] = torch.tensor(raw[:1] if broadcast and i else raw, dtype=dtype)
        elif str(arg.type) == "number":
            values[arg.name] = 2.0 if dtype.is_floating_point else 2
        else:
            values[arg.name] = "trunc" if broadcast else None
    return values


def fixture(op, dtype, broadcast):
    fn = getattr(getattr(torch.ops.aten, op.name[6:]), op.overload_name)
    if str(fn._schema) != str(op):
        raise ValueError("reference signature differs from the target")
    values = arguments(op, dtype, broadcast)
    pos = [values[a.name] for a in op.arguments if not a.kwarg_only]
    kw = {a.name: values[a.name] for a in op.arguments if a.kwarg_only}
    before = fixtures._encode(values)
    x = pos[0]
    storage = x.data_ptr()
    answer = fn(*pos, **kw)
    if answer is not x or answer.data_ptr() != storage or answer.shape != (2, 2):
        raise ValueError("reference replaced mutable argument or its metadata")
    fixture = {"name": ("broadcast_" if broadcast else "dense_") + str(dtype).split(".")[-1],
               "attributes": {}}
    dtypes = set()
    for arg in op.arguments:
        if str(arg.type) != "Tensor":
            fixture["attributes"]["param_" + arg.name] = before[arg.name]
        elif arg.name == "self":
            dst = tensor_case(fixtures._encode(answer), True, dtypes)
            dst["values"] = before["self"]["values"]
            fixture["self"] = dst
        else:
            fixture["input_" + arg.name] = tensor_case(before[arg.name], False, dtypes)
    return fixture


def lower(name, schema, *, blocked=()):
    # Storage rebinding, resize and other metadata operations can have the
    # same alias annotation. Only the reviewed arithmetic inventory is safe.
    if catalogue().get(name, {}).get("schema") != schema:
        raise ValueError("not a reviewed pointwise mutation")
    op = torch._C.parse_schema(schema)
    validate_schema(op)
    cases, dtypes = [], []
    broadcast = any(str(a.type) == "Tensor" for a in op.arguments[1:])
    for dtype in [torch.float32, torch.float16, torch.bfloat16, torch.float64, torch.int32]:
        if dtypes and not dtype.is_floating_point and any(str(a.type) == "number" for a in op.arguments):
            continue  # An integer Scalar must not be boxed as a double.
        try:
            sample = [fixture(op, dtype, False)]
            if broadcast:
                sample.append(fixture(op, dtype, True))
        except (RuntimeError, NotImplementedError):
            continue
        cases.extend(sample)
        dtypes.append(str(dtype).split(".")[-1])
    if not set(blocked).issubset(dtypes):
        raise ValueError("precision restriction outside the probed domain")
    if not cases:
        raise ValueError("no reproducible CPU mutation fixture")
    attrs, fields, checks, calls = [], [{"readwrite": "self"}], [], ["boxed::push(s, a.self);"]
    for arg in op.arguments[1:]:
        key = "input_" + arg.name
        if str(arg.type) == "Tensor":
            fields.append({"read": key})
            checks.append(f"if (!compatible(a.self, a.{key})) return Support::No(\"invalid broadcast or dtype\");")
            checks.append(f"f.read(a.{key});")
            calls.append(f"boxed::push(s, a.{key});")
        elif str(arg.type) == "number":
            attr = dict(name="param_" + arg.name, type="int64_t" if dtypes == ["int32"] else "double",
                        default=arg.default_value if arg.has_default_value() else 0)
            if attr["type"] == "double":
                attr.update(equality="representation", default=float(attr["default"]))
            attrs.append(attr)
            calls.append(f"boxed::push(s, v.{attr['name']});")
        else:
            attr, _, expr, _ = attributes.encode(arg, None, True)
            attrs.append(attr)
            calls.append(f"s.emplace_back({expr});")
    bad = deepcopy(cases[0])
    bad.update(name="overlapping_destination", expect_reject="contract")
    bad["self"].update(strides=[0, 1], values=[1]*4, expected=[1]*4)
    cases.append(bad)
    if broadcast:
        bad = deepcopy(cases[0])
        bad.update(name="would_resize_self", expect_reject="contract")
        bad["self"].update(shape=[1, 2], values=bad["self"]["values"][:2], expected=bad["self"]["values"][:2])
        cases.append(bad)
    # Keep the exact probes. A disallowed dtype must now be rejected before
    # writing any element, even when the caller bypasses automatic selection.
    for case in cases:
        if case["self"]["dtype"] in blocked:
            case["expect_reject"] = "contract"
            case["self"]["expected"] = case["self"]["values"][:]
    supported = [dt for dt in dtypes if dt not in blocked]
    if not supported:
        raise ValueError("no usable mutation precision")
    allowed = " || ".join("a.self.dtype() == DataType::" + RULE_DTYPES[dt] for dt in supported)
    spec = dict(id="infini." + name, version=1, overload="Tensor.inplace", signature=fields,
                attributes=attrs, rule={"header": f"mutation/{name}.h",
                "symbol": "infini::ops::rules::mutation::validate_" + name, "version": 1},
                dtypes=sorted(dtypes), semantics="Update the caller's self tensor in place via " + schema,
                limits="Nonempty contiguous tensors of equal dtype. Operands may broadcast to self "
                       "but must be disjoint from it. Scalar ranges are checked by ATen.")
    if blocked:
        # The contract's representable dtype domain includes negative inputs.
        # The generated support rule is stricter for this target SDK.
        spec["limits"] += " Unsupported on the probed SDK: " + ", ".join(sorted(blocked)) + "."
    suite = dict(contract=f"infini.{name}@1:Tensor.inplace", component={"format": "tensor_cases"}, cases=cases)
    header = f"""#pragma once
#include <mutation/validation.h>
namespace infini::ops::rules::mutation {{
template<unsigned Version, class A, class V>
Support validate_{name}(const Context &, const A &a, const V &, bool execution, bool) {{
  if (!({allowed})) return Support::No("unsupported mutation dtype");
  dense::Footprints f;
  f.write(a.self);
  {' '.join(checks)}
  return f.check(execution);
}}
}}
"""
    cpp = "".join(w.capitalize() for w in name.split("_"))
    body = f"""struct Impl{cpp} : Kernel<contracts::{cpp}> {{
  static Support accepts(const Args &, const Attrs &) {{ return Support::Yes(); }}
  static void run(const Args &a, const Attrs &v) {{
    static const auto op = c10::Dispatcher::singleton().findSchemaOrThrow("{op.name}", "{op.overload_name}");
    boxed::Stack s;
    s.reserve({len(calls)});
    {' '.join(calls)}
    op.callBoxed(&s);
  }}
}};
"""
    return spec, suite, header, body, cpp
