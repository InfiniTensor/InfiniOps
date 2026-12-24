import infini.ops
import pytest
import torch

from tests.utils import Payload, get_stream


@pytest.mark.auto_act_and_assert
@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
@pytest.mark.parametrize("mask_shape", ((4,), (1, 3, 4), (2, 3, 4)))
@pytest.mark.parametrize("tensor_value", (False, True), ids=("double", "tensor"))
def test_masked_fill(dtype, mask_shape, tensor_value, device, implementation_index):
    source = torch.arange(24, device=device, dtype=dtype).reshape(2, 3, 4)
    mask = (
        torch.arange(torch.Size(mask_shape).numel(), device=device) % 3 == 0
    ).reshape(mask_shape)
    value = (
        torch.tensor(-float("inf"), dtype=dtype, device=device)
        if tensor_value
        else -2.5
    )

    def masked_fill(source, mask, value, out):
        return _masked_fill(source, mask, value, out, implementation_index)

    def torch_masked_fill(source, mask, value, out):
        return out.copy_(source.masked_fill(mask, value))

    return Payload(
        masked_fill,
        torch_masked_fill,
        (source, mask, value, torch.empty_like(source)),
        {},
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    "operand",
    (
        "mask_dtype",
        "mask_shape",
        "mask_strides",
        "value_shape",
        "value_dtype",
        "out_dtype",
    ),
)
def test_native_masked_fill_rejects_invalid_operands(
    device, implementation_index, operand
):
    if device != "cuda" or implementation_index != 0:
        pytest.skip("requires the native CUDA MaskedFill implementation")

    source = torch.zeros((2, 3, 4), device=device)
    mask = torch.ones((3, 4), dtype=torch.bool, device=device)
    out = torch.empty_like(source)
    value = 1.0
    if operand == "mask_dtype":
        mask = mask.to(torch.int32)
    elif operand == "mask_shape":
        mask = mask[:, :2].contiguous()
    elif operand == "mask_strides":
        mask = torch.ones((4, 3), dtype=torch.bool, device=device).t()
    elif operand == "value_shape":
        value = torch.ones((1,), dtype=source.dtype, device=device)
    elif operand == "value_dtype":
        value = torch.tensor(1, dtype=torch.int32, device=device)
    else:
        out = torch.empty_like(source, dtype=torch.float16)

    with pytest.raises(ValueError, match="does not support these parameters"):
        _masked_fill(source, mask, value, out, implementation_index)


def _masked_fill(source, mask, value, out, implementation_index):
    infini.ops.masked_fill(
        source,
        mask,
        value,
        out,
        stream=get_stream(source.device),
        implementation_index=implementation_index,
    )
    return out
