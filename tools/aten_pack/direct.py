"""Select ATen output variants by schema, tags, device and tested dtype.

Never infer semantics from a spelling such as "out". Some out variants admit
casts that their functional counterparts do not. Only use independently
replayed, homogeneous floating-point or boolean inputs with a known output dtype.
Keep the functional route for promotion, broadcasting, lists, views,
multi-output and gradients without a verified shape-preserving variant.
"""
import torch


def _shape_preserving_gradient(functional, variant):
    """Check both overloads on meta tensors without starting a device runtime.

    Some derivatives lack the pointwise tag. Only consider the two-input
    derivative convention, and require out identity and no resize across ranks.
    The generated kernel independently checks each actual input and dtype.
    """
    inputs = functional._schema.arguments
    output = variant._schema.arguments[-1]
    if (len(inputs) != 2 or inputs[0].name != "grad_output" or output.name != "grad_input"
            or any(arg.kwarg_only for arg in inputs)):
        return False
    try:
        for shape in ((), (7,), (2, 3), (2, 3, 5)):
            grad = torch.empty(shape, device="meta", dtype=torch.float32)
            value = torch.empty_like(grad)
            result = functional(grad, value)
            if result.shape != grad.shape or result.dtype != grad.dtype:
                return False
            dst = torch.empty_like(grad)
            if variant(grad, value, **{output.name: dst}) is not dst or dst.shape != grad.shape:
                return False
    except (RuntimeError, TypeError, ValueError, AttributeError):
        return False
    return True


def pointwise_out(schema, registrations):
    if not registrations or len(schema.returns) != 1 or not schema.arguments:
        return None
    if schema.returns[0].alias_info or str(schema.returns[0].type) != "Tensor":
        return None
    if any(str(a.type) != "Tensor" or a.alias_info for a in schema.arguments):
        return None
    packet = getattr(torch.ops.aten, schema.name.removeprefix("aten::"))
    functional = getattr(packet, schema.overload_name or "default")
    tag = getattr(getattr(torch, "Tag", None), "pointwise", None)
    tagged = tag is not None and tag in getattr(functional, "tags", ())
    matches = []
    for variant in packet.overloads():
        candidate = getattr(packet, variant)._schema
        if len(candidate.arguments) != len(schema.arguments) + 1 or len(candidate.returns) != 1:
            continue
        dst, result = candidate.arguments[-1], candidate.returns[0]
        if not dst.kwarg_only or str(dst.type) != "Tensor" or str(result.type) != "Tensor":
            continue
        if not (dst.alias_info and dst.alias_info.is_write and result.alias_info and
                result.alias_info.is_write and dst.alias_info.after_set == result.alias_info.after_set):
            continue
        if any((a.name, str(a.real_type), a.kwarg_only) != (b.name, str(b.real_type), b.kwarg_only)
               or b.alias_info or b.has_default_value() != a.has_default_value()
               for a, b in zip(schema.arguments, candidate.arguments)):
            continue
        if registrations.get(str(candidate)):
            matches.append(candidate)
    if len(matches) != 1:
        return None
    match = matches[0]
    if tagged or _shape_preserving_gradient(functional, getattr(packet, match.overload_name)):
        return match
    return None


def emit(schema, registrations, suite):
    variant = pointwise_out(schema, registrations)
    if variant is None:
        return "", None
    allowed = set()
    for case in suite["cases"]:
        if case.get("expect_reject"):
            continue
        dst = case["out0"]
        inputs = {case["input_" + a.name]["dtype"] for a in schema.arguments}
        if len(inputs) == 1:
            allowed.add((inputs.pop(), dst["dtype"]))
    enums = {"bool": "Bool", "float16": "Half", "bfloat16": "BFloat16", "float32": "Float", "float64": "Double"}
    types = ", ".join(f"{{at::k{enums[x]}, at::k{enums[y]}}}" for x, y in sorted(allowed)
                      if x in enums and y in enums and (x == y or y == "bool"))
    if not types:
        return "", None
    return f'''static const auto direct = c10::Dispatcher::singleton().findSchemaOrThrow(
        "{variant.name}", "{variant.overload_name}");
    if (boxed::try_pointwise_out(direct, s, a.out0, {{{types}}})) return;
    ''', str(variant)
