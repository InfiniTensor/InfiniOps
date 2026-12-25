import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_ascend_argmax_rebinds_scalar_output(dtype, device, implementation_index):
    if device != "npu":
        pytest.skip("requires Ascend")

    # Keep both buffers alive so the second call uses a distinct address.
    inputs = torch.zeros(2, 32003, dtype=dtype)
    inputs[0, 17391] = 100
    inputs[1, 31] = 100
    logits = inputs.to(device)
    outputs = torch.tensor([-1, -1], dtype=torch.int64).to(device)
    for row in range(2):
        infini.ops.argmax(
            logits[row],
            None,
            False,
            outputs[row],
            stream=get_stream(logits.device),
            implementation_index=implementation_index,
        )
    assert torch.equal(outputs.cpu(), inputs.argmax(dim=1))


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


@pytest.mark.parametrize("batch", [1, 4, 16])
@pytest.mark.parametrize("dim", [1, -1])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_ascend_argmax_rows(batch, dim, dtype, device, implementation_index):
    if device != "npu":
        pytest.skip("requires Ascend")
    x = torch.zeros(batch, 73448, dtype=dtype)
    for col in (4, 73447):
        x.zero_()
        x[torch.arange(batch), col - torch.arange(batch) % 4] = 1
        x[:, 17] = 1
        logits = x.to(device)
        out = torch.full((batch,), -1, dtype=torch.int64, device=device)
        infini.ops.argmax(
            logits,
            dim,
            False,
            out,
            stream=get_stream(logits.device),
            implementation_index=implementation_index,
        )
        assert torch.equal(out.cpu(), x.argmax(dim=dim))
