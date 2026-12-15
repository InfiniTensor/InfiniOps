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
    torch.testing.assert_close(
        out.float(),
        F.conv1d(window.float(), w.float(), groups=16, dilation=2)
        .transpose(1, 2)
        .float(),
        rtol=0.02,
        atol=0.003,
    )
    torch.testing.assert_close(state, expected)
