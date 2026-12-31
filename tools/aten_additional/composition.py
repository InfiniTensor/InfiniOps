"""Select a reviewed ATen decomposition before registration, never on failure."""
import torch

from aten_pack import fixtures
from aten_pack.generate import lower


_HISTOGRAM = (
    "bucketize.Tensor", "scatter_add_", "zeros", "ones_like", "zeros_like", "where.self",
    "ge.Tensor", "le.Tensor", "gt.Tensor", "all", "logical_and", "sub.Scalar", "sub.Tensor",
    "clamp", "div_.Tensor", "sum", "reshape", "select.int", "slice.Tensor",
)
RECIPES = {
    "histogram": ("histogram.bin_ct", _HISTOGRAM + ("empty.memory_format", "aminmax.out", "linspace")),
    "histogram_edges": ("histogram.bins_tensor", _HISTOGRAM),
    "add_relu": ("_add_relu.Tensor", ("add.Tensor", "relu")),
}


def schema(target):
    op, _, variant = target.partition(".")
    return str(getattr(getattr(torch.ops.aten, op), variant or "default")._schema)


def resolve(name, target, admitted):
    if name not in RECIPES:
        return ()
    op, dependencies = RECIPES[name]
    try:
        if target != schema(op):
            return ()
        required = tuple(map(schema, dependencies))
    except AttributeError:
        return ()
    return required if all(admitted(key) for key in required) else ()


def provider(name, cpp):
    if name == "add_relu":
        body = """auto y = view(a.input_self).add(view(a.input_other), v.param_alpha).relu();
    boxed::Results result;
    result.check(a.out0, y);
    result.commit();"""
    else:
        edges = ("composition::uniform_edges(x, v.param_bins, v.param_range, a.out0)"
                 if name == "histogram" else "view(a.input_bins)")
        body = f"""auto x = view(a.input_self);
    auto edges = {edges};
    composition::histogram(a, x, edges, v.param_density);"""
    return f"""struct Impl{cpp} : Kernel<contracts::{cpp}> {{
  static Support accepts(const Args &, const Attrs &) {{ return Support::Yes(); }}
  static void run(const Args &a, const Attrs &v) {{
    {body}
  }}
}};
"""


def examples(name, target):
    """Replay every variant against the ordinary CPU ATen operation."""
    op = torch._C.parse_schema(target)
    x = torch.tensor([[-1., 0., .5, 1.], [1., 2., 3., 4.]])
    w = torch.arange(1., 9.).view_as(x)
    if name == "add_relu":
        matrix = torch.tensor([[-2.], [1.]])
        samples = [
            ("broadcast", [matrix, torch.tensor([1., 2., -3.])], {"alpha": -2.}),
            ("zero_alpha", [x, w], {"alpha": 0.}),
            ("positive_alpha", [x, -w], {"alpha": .25}),
        ]
    else:
        edge_mode = name == "histogram_edges"
        bins = torch.tensor([0., .5, 1., 3.]) if edge_mode else 3
        options = {} if edge_mode else {"range": [0., 3.]}
        samples = [
            ("closed_last_edge", [x, bins], options),
            ("weighted", [x, bins], dict(options, weight=w)),
            ("density", [x, bins], dict(options, density=True)),
            ("weighted_density", [x, bins], dict(options, weight=w, density=True)),
        ]
        if not edge_mode:
            samples += [("infer_range", [x, 5], {}),
                        ("constant_range", [torch.ones(5), 2], {}),
                        ("single_bin", [x, 1], {"range": [1., 1.]})]
    for label, args, kwargs in samples:
        _, suite, *_ = lower(name, op, (fixtures._encode([args, kwargs]), None),
                             accept_empty=len(op.returns) > 1)
        case = suite["cases"][0]
        case["name"] = label
        yield case
