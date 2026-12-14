import infini.ops
import pytest
import torch

from tests.utils import Payload, empty_strided, get_stream, randn_strided


# Format: (input_shape, repeats, dim, input_strides, out_strides)
_TEST_CASES = (
    pytest.param(
        (5,),
        3,
        0,
        None,
        None,
        id="one-dimensional",
    ),
    pytest.param(
        (2, 3),
        2,
        0,
        None,
        None,
        id="two-dimensional-first-dimension",
    ),
    pytest.param(
        (2, 3),
        4,
        1,
        None,
        None,
        id="two-dimensional-second-dimension",
    ),
    pytest.param(
        (2, 3, 4),
        2,
        -1,
        None,
        None,
        id="three-dimensional-negative-dimension",
    ),
    pytest.param(
        (2, 3, 4),
        1,
        1,
        None,
        None,
        id="repeat-once",
    ),
    pytest.param(
        (2, 3, 4),
        2,
        1,
        (20, 6, 1),
        (32, 5, 1),
        id="strided-input-and-output",
    ),
)


@pytest.mark.auto_act_and_assert
@pytest.mark.parametrize(
    "input_shape, repeats, dim, input_strides, out_strides",
    _TEST_CASES,
)
@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    (
        (torch.float32, 0, 0),
        (torch.float16, 0, 0),
        (torch.bfloat16, 0, 0),
    ),
)
def test_repeat_interleave(
    input_shape,
    repeats,
    dim,
    input_strides,
    out_strides,
    implementation_index,
    dtype,
    device,
    rtol,
    atol,
):
    input = randn_strided(
        input_shape,
        input_strides,
        dtype=dtype,
        device=device,
    )
    out_shape = list(input_shape)
    out_shape[dim % len(input_shape)] *= repeats
    out = empty_strided(
        tuple(out_shape),
        out_strides,
        dtype=dtype,
        device=device,
    )
    out.fill_(17)

    return Payload(
        lambda *args: _repeat_interleave(
            *args,
            implementation_index=implementation_index,
        ),
        _torch_repeat_interleave,
        (input, repeats, dim, out),
        {},
        rtol=rtol,
        atol=atol,
    )


def _repeat_interleave(input, repeats, dim, out, *, implementation_index):
    infini.ops.repeat_interleave(
        input,
        repeats,
        dim,
        out,
        stream=get_stream(input.device),
        implementation_index=implementation_index,
    )

    return out


def _torch_repeat_interleave(input, repeats, dim, out):
    out.copy_(torch.repeat_interleave(input, repeats, dim=dim))

    return out


@pytest.mark.parametrize("dim", (None, -1))
@pytest.mark.parametrize("repeats_kind", ("integer", "scalar_tensor", "tensor"))
@pytest.mark.parametrize("size_hint", (False, True))
def test_repeat_interleave_extended_contract(
    dim,
    repeats_kind,
    size_hint,
    device,
    implementation_index,
):
    input = torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3).T
    axis_size = input.numel() if dim is None else input.size(dim)
    if repeats_kind == "integer":
        repeats = 2
    elif repeats_kind == "scalar_tensor":
        repeats = torch.tensor(2, dtype=torch.int32, device=device)
    else:
        repeats = torch.arange(axis_size, dtype=torch.int64, device=device) % 3

    expected = torch.repeat_interleave(input, repeats, dim=dim)
    out = torch.empty_like(expected)
    output_size = expected.size(0 if dim is None else dim) if size_hint else None

    infini.ops.repeat_interleave(
        input,
        repeats,
        dim,
        output_size,
        out,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )

    torch.testing.assert_close(out, expected)
