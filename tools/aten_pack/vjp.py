"""Select exact first-order, nontrivial VJPs without duplicating named backward operators."""
import torch


def flatten(value):
    if isinstance(value, (tuple, list)):
        for x in value:
            yield from flatten(x)
    elif isinstance(value, torch.Tensor) and value.is_floating_point():
        yield value


def encoded(t):
    if not t.numel() or t.layout != torch.strided or not torch.isfinite(t).all():
        raise ValueError("invalid derivative")
    return dict(shape=list(t.shape), dtype=str(t.dtype).split(".")[-1],
                values=t.detach().reshape(-1).tolist())


def fixture(fn, pos, named):
    leaves = list(flatten(pos)) + list(flatten(list(named.values())))
    if not leaves:
        raise ValueError("no floating inputs")
    with torch.enable_grad():
        for x in leaves:
            x.requires_grad_(True)
        result = list(flatten(fn(*pos, **named)))
        if not result or not all(t.requires_grad for t in result):
            raise ValueError("non-differentiable result")
        grad = [torch.linspace(.25, .75, y.numel(), dtype=y.dtype).reshape(y.shape) for y in result]
        values = torch.autograd.grad(result, leaves, grad)
    if not any(torch.count_nonzero(t) for t in values):
        raise ValueError("trivial derivative")
    return list(map(encoded, grad)), list(map(encoded, values))


def candidates(mapping, existing):
    names = set(mapping) | existing
    for key, schema in mapping.items():
        root = key.split("_with_")[0]
        if any(x in key for x in ("backward", "dropout", "rrelu", "fused_", "amp_",
                                  "batch_norm", "instance_norm", "renorm", "random", "unsafe")):
            continue
        if any(x + "_backward" in names for x in (key, root)):
            continue
        yield key + "_backward", schema
