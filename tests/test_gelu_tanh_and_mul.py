import infini.ops
import pytest
import torch

from tests.utils import Payload, empty_strided, rand_strided


if not hasattr(infini.ops, "gelu_tanh_and_mul"):
    pytest.skip(
        "`gelu_tanh_and_mul` is not available on this platform",
        allow_module_level=True,
    )


def _torch_gelu_tanh_and_mul(input, out):
    d = input.shape[-1] // 2
    gate = input[..., :d].float()
    up = input[..., d:].float()
    expected = torch.nn.functional.gelu(gate, approximate="tanh") * up
    out.copy_(expected.to(out.dtype))
    return out


def _torch_gelu_tanh_and_mul_binary(gate, up, out):
    expected = torch.nn.functional.gelu(gate.float(), approximate="tanh") * up.float()
    out.copy_(expected.to(out.dtype))
    return out


def _gelu_tanh_and_mul(input, out, implementation_index=0):
    return infini.ops.gelu_tanh_and_mul(
        input, out=out, implementation_index=implementation_index
    )


def _gelu_tanh_and_mul_binary(gate, up, out, implementation_index=0):
    return infini.ops.gelu_tanh_and_mul(
        gate, up, out=out, implementation_index=implementation_index
    )


@pytest.mark.auto_act_and_assert
@pytest.mark.parametrize(
    "out_shape, input_strides, out_strides",
    (
        ((13, 8), None, None),
        ((16, 6144), None, None),
        ((1, 10240), None, None),
        ((4, 8, 2048), None, None),
        ((16, 5632), (13312, 1), (6656, 1)),
    ),
)
@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    (
        (torch.float32, 1e-5, 1e-5),
        (torch.float16, 2e-3, 2e-3),
        (torch.bfloat16, 1.5e-2, 1e-2),
    ),
)
def test_gelu_tanh_and_mul_fused(
    out_shape,
    input_strides,
    out_strides,
    implementation_index,
    dtype,
    device,
    rtol,
    atol,
):
    input_shape = (*out_shape[:-1], out_shape[-1] * 2)
    x = rand_strided(input_shape, input_strides, dtype=dtype, device=device)
    out = empty_strided(out_shape, out_strides, dtype=dtype, device=device)

    return Payload(
        lambda *args, **kwargs: _gelu_tanh_and_mul(
            *args, **kwargs, implementation_index=implementation_index
        ),
        _torch_gelu_tanh_and_mul,
        (x, out),
        {},
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.auto_act_and_assert
@pytest.mark.parametrize("shape", ((1, 256), (16, 1536), (4, 8, 512)))
@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    (
        (torch.float32, 1e-5, 1e-5),
        (torch.float16, 2e-3, 2e-3),
        (torch.bfloat16, 1.5e-2, 1e-2),
    ),
)
def test_gelu_tanh_and_mul_binary(
    shape,
    implementation_index,
    dtype,
    device,
    rtol,
    atol,
):
    gate = torch.randn(shape, dtype=dtype, device=device)
    up = torch.randn(shape, dtype=dtype, device=device)
    out = torch.empty(shape, dtype=dtype, device=device)

    return Payload(
        lambda *args, **kwargs: _gelu_tanh_and_mul_binary(
            *args, **kwargs, implementation_index=implementation_index
        ),
        _torch_gelu_tanh_and_mul_binary,
        (gate, up, out),
        {},
        rtol=rtol,
        atol=atol,
    )
