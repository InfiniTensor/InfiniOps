"""Dense real/imaginary test inputs for the generic ATen complex representation."""
import torch

from aten_pack import fixtures
from aten_pack.generate import lower as functional


def requests():
    x = torch.tensor([[1., 2., 3., 4.], [2., 1., 3., 1.]])
    y = torch.tensor([[2., 1., 0., 1.], [1., 1., 4., 0.]])
    packed = torch.stack([x, y], dim=-1)
    diag = torch.diag(torch.tensor([2., 3.]))
    yield "complex", [x, y], (), (0,)
    yield "polar", [x, y], (), (0,)
    yield "conj_physical", [packed], ("self",), (0,)
    yield "_fft_c2c", [packed, [1], 0, True], ("self",), (0,)
    yield "_fft_c2r", [packed, [1], 0, 6], ("self",), ()
    yield "_fft_r2c", [x, [1], 0, True], (), (0,)
    yield "linalg_eig", [diag], (), (0, 1)
    yield "linalg_eigvals", [diag], (), (0,)
    for prefix in ["fft", "ifft", "rfft", "ihfft"]:
        for suffix in ["", "2", "n"]:
            yield "fft_" + prefix + suffix, [x], (), (0,)


def catalogue():
    result = {}
    for symbol, inputs, reads, writes in requests():
        name = symbol.lstrip("_") + "_pairs"
        try:
            schema = getattr(torch.ops.aten, symbol).default._schema
        except AttributeError:
            result[name] = {"schema": None}
            continue
        result[name] = dict(schema=str(schema), sample=(fixtures._encode([inputs, {}]), None),
                            reads=reads, writes=writes)
    return result


def lower(name, row):
    op = torch._C.parse_schema(row["schema"])
    spec, suite, header, body, cpp = functional(
        name, op, row["sample"], complex_inputs=row["reads"], complex_outputs=row["writes"])
    spec["rule"]["header"] = f"mutation/{name}.h"
    header = header.replace("<aten_pack/dense.h>", "<mutation/dense.h>")
    return spec, suite, header, body, cpp
