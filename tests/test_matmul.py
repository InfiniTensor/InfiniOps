import infini.ops
import pytest
import torch

from tests.utils import Payload, empty_strided, get_stream, randn_strided


@pytest.mark.auto_act_and_assert
@pytest.mark.parametrize(
    "a_shape, b_shape, c_shape, a_strides, b_strides, c_strides",
    (
        ((4, 64), (64, 32), (4, 32), None, None, None),
        ((4, 64), (64, 32), (4, 32), (64, 1), None, None),
        ((4, 64), (64, 32), (4, 32), None, (1, 64), None),
        ((4, 64), (64, 32), (4, 32), (64, 1), (1, 64), None),
        ((4, 64), (64, 32), (4, 32), None, None, (64, 1)),
        ((2, 128), (128, 256), (2, 256), None, None, None),
        ((64,), (64,), (), (2,), (2,), None),
        ((64,), (64, 32), (32,), (2,), None, None),
        ((4, 64), (64,), (4,), None, (2,), None),
        ((2, 4, 64), (2, 64, 32), (2, 4, 32), None, None, None),
        ((2, 4, 64), (2, 64, 32), (2, 4, 32), (256, 1, 64), None, None),
        ((4, 8, 128), (4, 128, 64), (4, 8, 64), None, None, None),
        ((2, 1, 4, 64), (3, 64, 32), (2, 3, 4, 32), None, None, None),
    ),
)
@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    (
        (torch.float32, 1e-2, 1e-2),
        (torch.float16, 1e-2, 1e-2),
        (torch.bfloat16, 1e-2, 1e-2),
    ),
)
def test_matmul(
    a_shape,
    b_shape,
    c_shape,
    a_strides,
    b_strides,
    c_strides,
    dtype,
    device,
    rtol,
    atol,
):
    a = randn_strided(a_shape, a_strides, dtype=dtype, device=device)
    b = randn_strided(b_shape, b_strides, dtype=dtype, device=device)

    c = empty_strided(c_shape, c_strides, dtype=dtype, device=device)

    return Payload(
        _matmul,
        _torch_matmul,
        (a, b, c),
        {},
        rtol=rtol,
        atol=atol,
    )


def test_native_cpu_matmul_float64(device, implementation_index):
    if device != "cpu" or implementation_index != 0:
        pytest.skip("requires native CPU matmul")

    # The rows test cancellation in the sum and loss of input precision.
    a = torch.tensor(
        [[2**24, 1.0 + 2.0**-30], [1, 0], [-(2**24), 0]],
        dtype=torch.float64,
        device=device,
    ).T
    b = a.new_ones(3)
    out = a.new_empty(2)

    infini.ops.matmul(a, b, out, implementation_index=implementation_index)

    torch.testing.assert_close(out, torch.matmul(a, b), rtol=0, atol=0)


def _matmul(a, b, c):
    infini.ops.matmul(a, b, c, stream=get_stream(a.device))

    return c


def _torch_matmul(a, b, c):
    result = torch.matmul(a.float(), b.float()).to(c.dtype)
    c.copy_(result)

    return c
