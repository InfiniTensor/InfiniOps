"""Review inputs for missing overloads. All production calls use the shared ATen lowering."""
import torch

from aten_pack import fixtures
from aten_pack.generate import lower as functional


def _normalize(x, weight, bias, mean, invstd, eps):
    # invstd already includes epsilon.
    shape = [1, -1] + [1] * (x.ndim - 2)
    return (x - mean.view(shape)) * invstd.view(shape) * weight.view(shape) + bias.view(shape)


def _depthwise(x, weight, kernel_size, bias, stride, padding, dilation):
    return torch.nn.functional.conv2d(x, weight, bias, stride, padding, dilation, groups=x.shape[1])


# Some ATen bindings have no reference CPU registration. Independent oracle
# functions run only at generation time, never in a generated implementation.
REFERENCES = {"batch_norm_elemt": _normalize, "_conv_depthwise2d": _depthwise}


def requests():
    matrix = torch.tensor([[3., 0.], [0., 4.]])
    one = torch.tensor(1.)
    two = torch.tensor(2.)
    probabilities = torch.tensor([[0., 1.], [1., 0.]])
    x = torch.tensor([1., 2.])
    image = torch.arange(18, dtype=torch.float32).reshape(1, 2, 3, 3)
    yield "batch_norm_elemt", "batch_norm_elemt", [image, x, x, x, x, 1e-5]
    yield ("conv_depthwise2d", "_conv_depthwise2d",
           [image, torch.ones(2, 1, 2, 2), [2, 2], x, [1, 1], [0, 0], [1, 1]])
    # Separate direct gradients from any generated recomputation (VJP).
    yield ("adaptive_avg_pool3d_input_grad", "_adaptive_avg_pool3d_backward",
           [torch.ones(1, 1, 1, 1, 1), torch.ones(1, 1, 2, 2, 2)])
    yield "linalg_matrix_norm_string", "linalg_matrix_norm.str_ord", [matrix, "fro", [-2, -1], False]
    yield "linalg_norm_string", "linalg_norm.ord_str", [matrix, "fro", [-2, -1], False]
    yield "logspace_tensor_endpoints", "logspace.Tensor_Tensor", [one, two, 2, 2.]
    yield "logspace_tensor_start", "logspace.Tensor_Scalar", [one, 2., 2, 2.]
    yield "nuclear_norm_dim", "nuclear_norm.dim", [matrix, [-2, -1], False]
    yield "scatter_tensor_reduce", "scatter.reduce", [matrix, 1, torch.tensor([[1], [0]]), matrix, "add"]
    # These boundary cases check the binding deterministically on any backend.
    # They do not certify sampling quality or independently seed a device RNG.
    yield "bernoulli", "bernoulli", [probabilities]
    yield "multinomial", "multinomial", [probabilities, 1, True]
    yield "normal_tensor_mean", "normal.Tensor_float", [x, 0.]
    yield "normal_tensor_parameters", "normal.Tensor_Tensor", [x, torch.zeros_like(x)]
    yield "random_from", "random.from", [x, 4, 5]
    yield "random_to", "random.to", [x, 1]
    yield ("rrelu_with_noise_forward", "rrelu_with_noise_functional",
           [x, torch.zeros_like(x), .125, .25, True])


def catalogue():
    result = {}
    for name, target, values in requests():
        symbol, _, overload = target.partition(".")
        try:
            fn = getattr(getattr(torch.ops.aten, symbol), overload or "default")
        except AttributeError:
            result[name] = {"schema": None}
            continue
        args = fn._schema.arguments
        if len(values) > len(args):
            raise ValueError(f"unexpected reference schema for {target}")
        pos = [v for a, v in zip(args, values) if not a.kwarg_only]
        kw = {a.name: v for a, v in zip(args, values) if a.kwarg_only}
        result[name] = {"schema": str(fn._schema), "sample": (fixtures._encode([pos, kw]), None)}
    return result


def lower(name, row):
    op = torch._C.parse_schema(row["schema"])
    rng = any(str(a.real_type) == "Optional[Generator]" for a in op.arguments)
    result = functional(name, op, row["sample"], allow_rng=rng,
                        reference=REFERENCES.get(op.name.removeprefix("aten::")))
    spec, suite, header, body, cpp = result
    if rng:
        # Refuse random goldens, even when an explicit RNG consumer is intended.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(10937)
            repeated = functional(name, op, row["sample"], allow_rng=True)[1]
        if suite != repeated:
            raise ValueError("nondeterministic sampling fixture")
        spec["limits"] += " Uses the execution device's default PyTorch generator and advances its state."
    spec["rule"]["header"] = f"mutation/{name}.h"
    header = header.replace("<aten_pack/dense.h>", "<mutation/dense.h>")
    return spec, suite, header, body, cpp
