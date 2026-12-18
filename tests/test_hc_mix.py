import infini.ops
import pytest
import torch
from tests.utils import get_stream


@pytest.mark.parametrize("s,d,rows", [(2, 83, 1), (4, 128, 19), (4, 5120, 32)])
@pytest.mark.parametrize("steps", [1, 20])
def test_hc_mix(device, implementation_index, s, d, rows, steps):
    k = s * (2 + s)
    x = torch.randn((rows, s, d), device=device, dtype=torch.bfloat16)
    x[0] = 0
    weight = torch.randn(k, s * d, device=device) / (s * d) ** 0.5
    scale = torch.tensor([0.75, 0.2, 1.25], device=device)
    base = torch.linspace(-2, 2, k, device=device)
    out = torch.empty((rows, k), device=device)
    eps = 1.0e-6
    infini.ops.hc_mix(
        x,
        weight,
        scale,
        base,
        1.0e-20,
        eps,
        steps,
        out,
        stream=get_stream(x.device),
        implementation_index=implementation_index,
    )
    z = x.flatten(1).cpu().float()
    p = (z @ weight.cpu().T) * torch.rsqrt(z.square().mean(1, keepdim=True) + 1.0e-20)
    raw = p * scale.cpu().repeat_interleave(torch.tensor([s, s, s * s])) + base.cpu()
    comb = raw[:, 2 * s :].view(rows, s, s).softmax(-1) + eps
    for i in range(steps):
        if i:
            comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(1, keepdim=True) + eps)
    ref = torch.cat(
        (raw[:, :s].sigmoid() + eps, 2 * raw[:, s : 2 * s].sigmoid(), comb.flatten(1)),
        dim=1,
    )
    torch.testing.assert_close(out.cpu(), ref, rtol=2e-5, atol=5e-6)
