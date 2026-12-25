import infini.ops
import pytest
import torch

from tests.utils import (
    cuda_family_platform,
    Payload,
    empty_strided,
    get_stream,
    randn_strided,
)

_FLOAT_DTYPE_CASES = (
    (torch.float32, 1e-6, 1e-6),
    (torch.float16, 1e-3, 1e-3),
    (torch.bfloat16, 1e-2, 5e-3),
)

_PAD_CASES = (
    ((13, 4), (1, 2), (13, 7)),
    ((13, 4, 4), (0, 0, 1, 1), (13, 6, 4)),
    ((16, 5632), (0, 8), (16, 5640)),
    ((2, 3), (1, 1, 2, 2), (6, 5)),
)


@pytest.mark.auto_act_and_assert
@pytest.mark.parametrize("input_shape, pad, out_shape", _PAD_CASES)
@pytest.mark.parametrize("value", [0.0, -1.25])
@pytest.mark.parametrize("dtype, rtol, atol", _FLOAT_DTYPE_CASES)
def test_pad(input_shape, pad, out_shape, value, dtype, device, rtol, atol):
    if device == "cuda" and cuda_family_platform(infini.ops.Pad) == "kunlun":
        pytest.skip(
            "kunlun pad is a stub in this commit; implementation lands with 021"
        )
    if device == "npu":
        if dtype == torch.bfloat16 and not torch.npu.is_bf16_supported():
            pytest.skip("This NPU does not support BF16")
        # Avoid the NPU normal_ kernel during input preparation.
        input = torch.randn(input_shape, dtype=dtype).to(device)
    else:
        input = randn_strided(input_shape, None, dtype=dtype, device=device)
    out = empty_strided(out_shape, None, dtype=dtype, device=device)

    return Payload(
        _pad,
        _torch_pad,
        (input, out),
        {"pad": pad, "value": value},
        rtol=rtol,
        atol=atol,
    )


def _pad(input, out, *, pad, value, **kwargs):
    infini.ops.pad(
        input, pad, "constant", value, out, stream=get_stream(input.device), **kwargs
    )

    return out


def _torch_pad(input, out, *, pad, value):
    out.copy_(torch.nn.functional.pad(input, tuple(pad), mode="constant", value=value))

    return out
