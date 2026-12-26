import infini.ops
import pytest
import torch

from tests.utils import Payload, empty_strided, get_stream, randn_strided


@pytest.mark.auto_act_and_assert
@pytest.mark.parametrize(
    "input_shape, other_shape, input_strides, other_strides, out_strides",
    (
        ((), (), None, None, None),
        ((0, 4), (1, 4), None, None, None),
        ((13, 4), (13, 4), None, None, None),
        ((2, 3, 5), (5,), None, None, None),
        ((3, 1), (1, 5), (2, 1), (10, 2), (10, 2)),
        ((13, 4, 4), (13, 1, 4), None, None, None),
        ((13, 4, 4), (13, 4, 1), None, None, None),
    ),
)
@pytest.mark.parametrize(
    "dtype, rtol, atol",
    (
        (torch.float32, 1e-6, 1e-7),
        (torch.float16, 1e-3, 1e-3),
        (torch.bfloat16, 1e-2, 5e-3),
    ),
)
def test_div(
    input_shape,
    other_shape,
    input_strides,
    other_strides,
    out_strides,
    dtype,
    device,
    rtol,
    atol,
):
    input = randn_strided(input_shape, input_strides, dtype=dtype, device=device)
    other = randn_strided(other_shape, other_strides, dtype=dtype, device=device)
    other.abs_().add_(0.5)
    out_shape = torch.broadcast_shapes(input_shape, other_shape)
    out = empty_strided(out_shape, out_strides, dtype=dtype, device=device)

    return Payload(_div, _torch_div, (input, other, out), {}, rtol=rtol, atol=atol)


@pytest.mark.parametrize("tokens", (1, 13, 4096))
@pytest.mark.parametrize("dim", (1, 2), ids=("column", "row"))
@pytest.mark.parametrize("inplace", (False, True), ids=("out_of_place", "inplace"))
def test_div_glm5_flash_sinkhorn(tokens, dim, inplace, device):
    projected = torch.rand((tokens, 24), dtype=torch.float32, device=device)
    comb = projected.view(tokens, 6, 4)[:, 2:, :]
    assert comb.stride() == (24, 4, 1)
    denominator = comb.sum(dim=dim, keepdim=True) + 1e-6
    expected = torch.div(comb, denominator)
    before = projected.clone()
    out = comb if inplace else torch.empty_like(comb)

    _div(comb, denominator, out)

    torch.testing.assert_close(out, expected, rtol=1e-6, atol=1e-7)
    if inplace:
        torch.testing.assert_close(projected[:, :8], before[:, :8], rtol=0, atol=0)
    else:
        torch.testing.assert_close(projected, before, rtol=0, atol=0)


def _div(input, other, out):
    infini.ops.div(input, other, out, stream=get_stream(input.device))
    return out


def _torch_div(input, other, out):
    return torch.div(input, other, out=out)
