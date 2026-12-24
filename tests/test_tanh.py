import infini.ops
import pytest
import torch

from tests.utils import Payload, empty_strided, get_stream, randn_strided

_SHAPE_CASES = (
    ((13, 4), None, None),
    ((13, 4), (10, 1), (10, 1)),
    ((13, 4, 4), None, None),
    ((13, 4, 4), (20, 4, 1), (20, 4, 1)),
    ((16, 5632), None, None),
    ((4, 4, 5632), None, None),
)

_FLOAT_DTYPE_CASES = (
    (torch.float32, 1e-6, 1e-6),
    (torch.float16, 1e-3, 1e-3),
    (torch.bfloat16, 1e-2, 5e-3),
)


def _is_metax_native(device, implementation_index):
    return (
        device == "cuda"
        and implementation_index == 0
        and 0 in infini.ops.Tanh.active_implementation_indices("metax")
    )


@pytest.mark.auto_act_and_assert
@pytest.mark.parametrize("shape, input_strides, out_strides", _SHAPE_CASES)
@pytest.mark.parametrize(("dtype", "rtol", "atol"), _FLOAT_DTYPE_CASES)
def test_tanh(
    shape,
    input_strides,
    out_strides,
    dtype,
    device,
    implementation_index,
    rtol,
    atol,
):
    input = randn_strided(shape, input_strides, dtype=dtype, device=device)
    out = empty_strided(shape, out_strides, dtype=dtype, device=device)

    return Payload(
        lambda input, out: _tanh(input, out, implementation_index),
        _torch_tanh,
        (input, out),
        {},
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.parametrize(("dtype", "rtol", "atol"), _FLOAT_DTYPE_CASES)
@pytest.mark.parametrize("inplace", (False, True))
def test_tanh_metax_native_values(
    device, implementation_index, dtype, rtol, atol, inplace
):
    if not _is_metax_native(device, implementation_index):
        pytest.skip("requires native MetaX Tanh")

    values = torch.tensor(
        [
            float("-inf"),
            -6,
            -1,
            -0.03,
            -0.0,
            0.0,
            0.03,
            1,
            6,
            float("inf"),
            float("nan"),
        ]
    )
    source = torch.cat((values, torch.linspace(-10, 10, 4097))).to(dtype)
    expected = source.float().tanh().to(dtype)
    input = source.to(device)
    out = input if inplace else torch.empty_like(input)
    actual = _tanh(input, out, implementation_index).cpu()

    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol, equal_nan=True)
    assert torch.equal(torch.signbit(actual[4:6]), torch.signbit(expected[4:6]))


@pytest.mark.parametrize("shape", ((), (0,), (2, 0, 3)))
def test_tanh_metax_native_scalar_and_empty(device, implementation_index, shape):
    if not _is_metax_native(device, implementation_index):
        pytest.skip("requires native MetaX Tanh")

    input = torch.full(shape, 0.25, device=device)
    out = torch.empty_like(input)
    result = _tanh(input, out, implementation_index).cpu()

    torch.testing.assert_close(result, input.cpu().tanh())


def test_tanh_metax_native_rejects_invalid_operands(device, implementation_index):
    if not _is_metax_native(device, implementation_index):
        pytest.skip("requires native MetaX Tanh")

    input = torch.zeros((2, 3), device=device)
    out = torch.empty_like(input)
    _tanh(input, out, implementation_index)

    storage = torch.zeros(7, device=device)
    invalid = (
        (input, torch.empty((1, 3), device=device).expand_as(input)),
        (input, input.view(3, 2).t()),
        (input, out.view(3, 2)),
        (input, out.to(torch.float16)),
        (storage[:6].view(2, 3), storage[1:].view(2, 3)),
    )
    for source, target in invalid:
        with pytest.raises(
            ValueError, match="support|invalid CUDA pointwise layout or storage overlap"
        ):
            _tanh(source, target, implementation_index)


def _tanh(input, out, implementation_index):
    infini.ops.tanh(
        input,
        out,
        stream=get_stream(input.device),
        implementation_index=implementation_index,
    )

    return out


def _torch_tanh(input, out):
    out.copy_(torch.tanh(input))

    return out
