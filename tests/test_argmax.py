import infini.ops
import pytest

import torch
from tests.utils import get_stream


@pytest.mark.parametrize(
    "dtype",
    (torch.float32, torch.float16, torch.bfloat16),
)
def test_argmax_flattened(dtype, device, implementation_index):
    if device != "cuda":
        pytest.skip("argmax requires a CUDA-family backend")

    input = torch.randn(32_003, dtype=dtype, device=device)
    input[17_391] = 100
    out = torch.full((), -1, dtype=torch.int64, device=device)

    result = infini.ops.argmax(
        input,
        None,
        False,
        out,
        stream=get_stream(input.device),
        implementation_index=implementation_index,
    )

    assert result is None
    assert out.item() == torch.argmax(input).item()


def test_argmax_non_default_stream(device, implementation_index):
    if device != "cuda":
        pytest.skip("non-default streams require a CUDA-family backend")

    input = torch.randn(32_003, dtype=torch.float16, device=device)
    input[17_391] = 100
    out = torch.full((), -1, dtype=torch.int64, device=device)
    expected = torch.argmax(input).item()
    torch.cuda.synchronize()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    # If the provider ignores the explicit stream, this delay keeps its work
    # from completing before the requested stream is synchronized.
    torch.cuda._sleep(50_000_000)
    try:
        infini.ops.argmax(
            input,
            None,
            False,
            out,
            stream=stream.cuda_stream,
            implementation_index=implementation_index,
        )
        stream.synchronize()
        with torch.cuda.stream(stream):
            actual = out.cpu().item()
        assert actual == expected
    finally:
        torch.cuda.synchronize()


@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
@pytest.mark.parametrize("batch", (1, 4, 16, 61))
@pytest.mark.parametrize("keepdim", (False, True))
def test_cambricon_argmax_last_dimension(
    dtype, batch, keepdim, device, implementation_index
):
    if device != "mlu":
        pytest.skip("requires Cambricon batched Argmax")

    logits = torch.randn(batch, 129_280, dtype=dtype)
    logits[:, [7, 86_470]] = 100  # Equal maxima in separate shards.
    logits[0, [625, 110_000]] = float("nan")
    if batch >= 4:
        logits[1].fill_(float("-inf"))
        logits[2].fill_(-1)
        logits[2, 11] = -0.0
        logits[2, 110_000] = 0.0
        logits[3].fill_(-1)
        logits[3, 12] = 0
        logits[3, 110_000] = torch.finfo(dtype).smallest_normal / 2

    expected = logits.argmax(dim=-1, keepdim=keepdim)
    inp = logits.to(device)
    out = torch.empty_like(expected, device=device)
    for dim in (-1, 1):
        infini.ops.argmax(
            inp,
            dim,
            keepdim,
            out,
            stream=get_stream(inp.device),
            implementation_index=implementation_index,
        )
        torch.testing.assert_close(out.cpu(), expected)
