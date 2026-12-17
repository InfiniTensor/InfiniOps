import infini.ops
import torch

from tests.utils import get_stream


def test_fp8_moe_shared_infinilm(device, implementation_index):
    # Three tokens and two routes exercise the odd-row scratch layout.
    x = torch.zeros(3, 128)
    x[:, 0] = 16
    x[:, 1] = torch.arange(1, 4)
    up = torch.zeros(2, 512, 128)
    up[:, :256, 0] = 1
    up[:, 256:, 1] = 1
    down = torch.zeros(2, 128, 256)
    down[0, :, 0] = 1
    down[1, :, 0] = 2
    ids = torch.tensor([[1, 0], [0, 1], [1, 0]], dtype=torch.int32)
    weights = torch.tensor([[0.25, 0.75]]).repeat(3, 1)
    out = torch.empty(9, 128, dtype=torch.bfloat16, device=device)

    def fp8(t):
        return t.to(torch.float8_e4m3fn).view(torch.uint8).to(device)

    infini.ops.fp8_moe_shared_infinilm(
        fp8(x),
        torch.ones(3, 1, device=device),
        ids.to(device),
        weights.to(device),
        fp8(up),
        torch.ones(2, 4, 1, device=device),
        fp8(down),
        torch.ones(2, 1, 2, device=device),
        fp8(up[0]),
        torch.ones(4, 1, device=device),
        fp8(down[0]),
        torch.ones(1, 2, device=device),
        20.0,
        out,
        stream=get_stream(out.device),
        implementation_index=implementation_index,
    )
    # SiLU(16) rounds to 16 in BF16. Shared rows have no routing weight.
    shared = 16 * x[:, 1]
    routed = shared[:, None] * (ids + 1) * weights
    expected = torch.cat((routed.flatten(), shared))[:, None].expand_as(out)
    torch.testing.assert_close(out.cpu(), expected.bfloat16(), rtol=0, atol=0)
