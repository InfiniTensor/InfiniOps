import infini.ops
import pytest
import torch
import torch.nn.functional as F

from tests.utils import get_stream

if not hasattr(infini.ops, "PlePagedDepthwiseConv1d"):
    pytest.skip(
        "`PlePagedDepthwiseConv1d` is not available on this platform",
        allow_module_level=True,
    )


@pytest.mark.parametrize("seq", [1, 7])
def test_ple_paged_depthwise_conv1d(seq, device, implementation_index):
    state, x, w = (
        (torch.randn(4, 16, 4, device=device) * 0.2).bfloat16(),
        (torch.randn(2, seq, 16, device=device) * 0.2).bfloat16(),
        (torch.randn(16, 1, 3, device=device) * 0.2).bfloat16(),
    )
    out = torch.empty_like(x)
    start, end = (
        torch.tensor([1, 2], dtype=torch.int64, device=device),
        torch.tensor([1, 3], dtype=torch.int64, device=device),
    )
    window = torch.cat([state[start], x.transpose(1, 2)], -1)
    expected = state.clone()
    expected[end] = window[:, :, -4:]
    before = state.clone()

    def run():
        infini.ops.ple_paged_depthwise_conv1d(
            x,
            w,
            state,
            start,
            end,
            2,
            out,
            stream=get_stream(device),
            implementation_index=implementation_index,
        )

    run()
    if device == "cuda" and torch.version.cuda:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        state.copy_(before)
        out.fill_(float("nan"))
        graph.replay()

    torch.testing.assert_close(
        out.float(),
        F.conv1d(window.float(), w.float(), groups=16, dilation=2)
        .transpose(1, 2)
        .float(),
        rtol=0.02,
        atol=0.003,
    )
    torch.testing.assert_close(state, expected)


def test_ple_conv_slot_and_alias(device, implementation_index):
    x = torch.ones((1, 1, 16), device=device, dtype=torch.bfloat16)
    w = torch.ones((16, 1, 3), device=device, dtype=x.dtype)
    state = torch.zeros((2, 16, 4), device=device, dtype=x.dtype)
    slot = torch.tensor([2], device=device, dtype=torch.int64)

    def run(out):
        infini.ops.ple_paged_depthwise_conv1d(
            x,
            w,
            state,
            slot,
            slot,
            2,
            out,
            stream=get_stream(device),
            implementation_index=implementation_index,
        )

    y = torch.zeros_like(x)
    run(y)
    torch.testing.assert_close(y, torch.zeros_like(y))
    with pytest.raises((ValueError, RuntimeError), match="overlap"):
        run(x)


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_ple_conv_mixed_slots(device, implementation_index, index_dtype):
    # The invalid requests must leave both the destination and output intact.
    x = torch.ones((3, 1, 512), device=device, dtype=torch.bfloat16)
    w = torch.ones((512, 1, 3), device=device, dtype=x.dtype)
    state = torch.full((3, 512, 4), 2, device=device, dtype=x.dtype)
    y = torch.full_like(x, -7)
    initial = torch.tensor([0, -1, 1], device=device, dtype=index_dtype)
    final = torch.tensor([2, 0, 3], device=device, dtype=index_dtype)
    expected = state.clone()
    expected[2, :, -1] = 1
    infini.ops.ple_paged_depthwise_conv1d(
        x, w, state, initial, final, 2, y,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    torch.testing.assert_close(y[0], torch.full_like(y[0], 5))
    torch.testing.assert_close(y[1:], torch.full_like(y[1:], -7))
    torch.testing.assert_close(state, expected)
