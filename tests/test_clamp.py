import infini.ops
import pytest
import torch

from tests.utils import Payload, get_stream


@pytest.mark.auto_act_and_assert
@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
@pytest.mark.parametrize("tensor_bounds", (False, True), ids=("double", "tensor"))
@pytest.mark.parametrize(
    "lower, upper",
    (
        (-2.0, 1.5),
        (-float("inf"), 0.5),
        (-0.5, float("inf")),
        (-float("inf"), float("inf")),
        (None, 0.5),
        (-0.5, None),
        (1.5, -2.0),
    ),
)
def test_clamp(dtype, tensor_bounds, lower, upper, device, implementation_index):
    source = torch.tensor(
        [[-float("inf"), -4, -0.5], [0, 0.5, float("inf")]],
        dtype=dtype,
        device=device,
    )
    if tensor_bounds:
        if lower is not None:
            lower = torch.tensor(lower, dtype=dtype, device=device)
        if upper is not None:
            upper = torch.tensor(upper, dtype=dtype, device=device)

    def clamp(source, lower, upper, out):
        infini.ops.clamp(
            source,
            lower,
            upper,
            out,
            stream=get_stream(source.device),
            implementation_index=implementation_index,
        )
        return out

    def torch_clamp(source, lower, upper, out):
        return torch.clamp(source, min=lower, max=upper, out=out)

    return Payload(
        clamp,
        torch_clamp,
        (source, lower, upper, torch.empty_like(source)),
        {},
        rtol=0,
        atol=0,
    )
