"""Named first derivatives for a declared subset of forward tensor operands.

Each entry defines a forward schema, required gradients, and a reference
example. A shape-only primal is legal only when its gradient is independent
of that primal's value. These declarations are reviewed derivative contracts,
not an automatic inference based on tracing one tensor.
"""
from dataclasses import dataclass
import torch

from . import fixtures, vjp


@dataclass(frozen=True)
class Gradient:
    op: object
    wrt: tuple
    metadata: tuple
    args: tuple
    kwargs: dict

    def reference(self, values):
        schema = self.op._schema
        bound = {arg.name: value for arg, value in zip(schema.arguments, values)}
        ordered = tuple(k for k in bound if k in self.wrt)
        if not ordered or ordered != self.wrt or not set(self.metadata).issubset(ordered):
            raise ValueError("gradient operands must be unique and in schema order")
        leaves = [bound[k] for k in ordered]
        if not all(isinstance(t, torch.Tensor) and t.is_floating_point() for t in leaves):
            raise ValueError("expected floating-point gradient operands")
        def evaluate():
            args = [bound[a.name] for a in schema.arguments if not a.kwarg_only]
            kwargs = {a.name: bound[a.name] for a in schema.arguments if a.kwarg_only}
            with torch.enable_grad():
                for key in ordered:
                    bound[key].requires_grad_(True)
                y = self.op(*args, **kwargs)
                if not isinstance(y, torch.Tensor) or not y.is_floating_point():
                    raise ValueError("expected one floating-point result")
                dy = torch.linspace(.25, .75, y.numel(), dtype=y.dtype).reshape(y.shape)
                return dy, torch.autograd.grad(y, [bound[k] for k in ordered], dy)
        dy, expected = evaluate()
        if self.metadata:
            for key in self.metadata:
                bound[key] = torch.zeros_like(bound[key])
            torch.testing.assert_close(evaluate()[1], expected, equal_nan=False)
        return vjp.encoded(dy), [vjp.encoded(t) for t in expected]


def definitions():
    # Sample sizes and values are confined to the test data. Tensor metadata,
    # scalar arguments, axes and optional arguments are supplied by the caller.
    ops = torch.ops.aten
    x = torch.tensor([[1., 2., 4.], [3., 1., 2.]])
    y = torch.tensor([[2., 1., 3.]])
    pair = ("self", "other")
    one = ("self",)
    return {
        "add_grad": Gradient(ops.add.Tensor, pair, pair, (x, y), {"alpha": .5}),
        "sub_grad": Gradient(ops.sub.Tensor, pair, pair, (x, y), {"alpha": .5}),
        "mul_grad": Gradient(ops.mul.Tensor, pair, (), (x, y), {}),
        "mean_grad": Gradient(ops.mean.dim, one, one, (x, [1], True), {}),
        "rsqrt_grad": Gradient(ops.rsqrt.default, one, (), (x,), {}),
        "pow_grad": Gradient(ops.pow.Tensor_Tensor, ("self", "exponent"), (), (x, y), {}),
        "pow_scalar_grad": Gradient(ops.pow.Tensor_Scalar, one, (), (x, 2.), {}),
        "pow_scalar_left_grad": Gradient(ops.pow.Scalar, ("exponent",), (), (2., x), {}),
        "masked_fill_grad": Gradient(ops.masked_fill.Tensor, ("self", "value"),
                                     ("self", "value"), (x, x > 2, torch.tensor(1.)), {}),
        "repeat_interleave_grad": Gradient(ops.repeat_interleave.self_Tensor, one, one,
                                             (x, torch.tensor([1, 2, 1]), 1), {}),
        "repeat_interleave_scalar_grad": Gradient(ops.repeat_interleave.self_int, one, one,
                                                    (x, 2, 1), {}),
        "cross_entropy_loss_grad": Gradient(ops.cross_entropy_loss.default, one, (),
                                              (x, torch.tensor([1, 0]), torch.tensor([1., 2., 3.]),
                                               1, -100, .1), {}),
    }


def prepare():
    contracts = definitions()
    catalog, captures = {}, {}
    for name, spec in contracts.items():
        schema = str(spec.op._schema)
        catalog[name] = schema
        captures[schema] = [[[fixtures._encode(spec.args),
                              {k: fixtures._encode(v) for k, v in spec.kwargs.items()}], None]]
    return contracts, catalog, captures
