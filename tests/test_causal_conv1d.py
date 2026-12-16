import infini.ops
import pytest
import torch
import torch.nn.functional as F

from tests.utils import get_stream

if not hasattr(infini.ops, "CausalConv1d"):
    pytest.skip("CausalConv1d is unavailable", allow_module_level=True)


@pytest.mark.parametrize("length", [1, 17])
@pytest.mark.smoke
@pytest.mark.parametrize("apply_silu", [False, True])
def test_causal_conv1d(device, implementation_index, length, apply_silu):
    x = torch.randn((2, length, 16), device=device)
    w = torch.randn((16, 1, 4), device=device)
    state = torch.randn((2, 16, 3), device=device)
    final = torch.empty_like(state)
    y = torch.empty_like(x)

    def run():
        infini.ops.causal_conv1d(
            x,
            w,
            state,
            None,
            None,
            None,
            None,
            y,
            final,
            stream=get_stream(device),
            implementation_index=implementation_index,
            **({"apply_silu": True} if apply_silu else {}),
        )

    def check():
        window = torch.cat((state, x.transpose(1, 2)), dim=-1)
        expected = F.conv1d(window, w, groups=16).transpose(1, 2)
        torch.testing.assert_close(
            y, F.silu(expected) if apply_silu else expected, atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(final, window[:, :, -3:])

    run()
    check()
    if device == "cuda" and torch.version.cuda:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        x.neg_()
        graph.replay()
        check()
