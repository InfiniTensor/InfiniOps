"""Supplement the functional package with reviewed ATen calls and factories."""
import torch

from . import fixtures
from aten_catalog import select


def direct():
    # Distinct operand schemas only. No out/in-place copies or dtype aliases.
    x = torch.tensor([[1., 2., 4.], [5., 7., 9.]])
    # Recurrent networks use nonzero weights and initial state; no dropout.
    recurrent = {}
    for op, gates in (("rnn_relu", 1), ("rnn_tanh", 1), ("gru", 3), ("lstm", 4)):
        hidden = torch.tensor([[[.25, .5]]])
        hx = [hidden, hidden * .5] if op == "lstm" else hidden
        weights = [torch.full((gates * 2, 3), .125), torch.full((gates * 2, 2), .25)]
        recurrent[op] = (x.unsqueeze(1), hx, weights, False, 1, 0., False, False, False)
    a = torch.diag(torch.tensor([1., 2., 3.]))
    ld, pivots = torch.linalg.ldl_factor(a)
    batched = torch.stack([x, x + 1])
    return {
        **recurrent,
        "addbmm": (a, batched.transpose(1, 2), batched),
        "baddbmm": (a.expand(2, 3, 3), batched.transpose(1, 2), batched),
        "linalg_ldl_solve": (ld, pivots, x.t()),
        "linalg_solve_with_lu": (a, x.t()),
        "linalg_matrix_exp": (torch.tensor([[0., 1.], [-1., 0.]]),),
        "linalg_eigh": (a,), "linalg_svd": (a.flip((0, 1)),),
        "conv_transpose3d": (x.reshape(1, 1, 1, 2, 3), torch.ones(1, 1, 2, 2, 2), None),
        "unique_dim": (torch.cat((x, x)), 0, True, True, True),
        "unique_dim_consecutive": (torch.cat((x, x)), 0, True, True),
        "bartlett_window": (8, False), "hann_window": (8, False),
        "blackman_window": (8, False), "kaiser_window": (8, False, 1.5),
        "hamming_window": (8, False, .54, .46),
        "fft_fftfreq": (8,), "fft_rfftfreq": (8,),
        "ones": ([2, 3],), "zeros": ([2, 3],), "full": ([2, 3], 1.25),
        "eye": (3, 4), "scalar_tensor": (1.25,),
        "linspace": (.25, 1., 4), "logspace": (.25, 1., 4, 2.),
        "triu_indices": (3, 4), "tril_indices": (3, 4),
        "kthvalue": (x, 2), "bincount": (torch.tensor([0, 2, 1, 2]),),
        "index": (x, [torch.tensor([1, 0])]),
        "index_put": (x, [torch.tensor([1])], x[:1]),
        "sub": (x, x / 2), "sub_scalar": (x, 0.25),
        "int_mm": (torch.ones(17, 32, dtype=torch.int8), torch.ones(32, 32, dtype=torch.int8)),
        "native_dropout_backward": (x, x > 3, 2.),
    }


def prepare(schemas, existing, dispatch):
    targets, samples, skipped = {}, {}, {}
    available = select(schemas, set())
    if dispatch:
        available.update(select(dispatch["registrations"], set()))
    for name, xs in direct().items():
        if name in existing or name not in available:
            continue
        schema = available[name]
        if dispatch and not dispatch["registrations"].get(schema):
            skipped[name] = "missing registration or schema drift"
            continue
        targets[name] = schema
        samples[schema] = [[[fixtures._encode(xs), {}], None]]
    return targets, samples, skipped
