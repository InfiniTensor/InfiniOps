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

    infini.ops._deepseek_v4.fp8_moe_shared_infinilm(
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


def test_fp8_moe_shared_ordered_gate(device, implementation_index):
    # A fifth row forces the regular SQMMA path for the same first four rows.
    if torch.device(device).type != "musa":
        import pytest

        pytest.skip("Moore decode specialization")
    rng = torch.Generator().manual_seed(904)

    def data(*shape):
        values = torch.randn(*shape, generator=rng)
        return values.to(torch.float8_e4m3fn).view(torch.uint8).to(device)

    def scales(*shape):
        return (torch.rand(*shape, generator=rng) * 0.2).to(device)

    x, xs = data(5, 4096), scales(5, 32)
    ids = torch.stack([torch.randperm(8, generator=rng)[:6] for _ in range(5)])
    ids = ids.int().to(device)
    weights = scales(5, 6)
    params = (
        data(8, 512, 4096),
        scales(8, 4, 32),
        data(8, 4096, 256),
        scales(8, 32, 2),
        data(512, 4096),
        scales(4, 32),
        data(4096, 256),
        scales(32, 2),
    )

    def project(n):
        output = torch.empty((n * 7, 4096), device=device, dtype=torch.bfloat16)
        infini.ops._deepseek_v4.fp8_moe_shared_infinilm(
            x[:n],
            xs[:n],
            ids[:n],
            weights[:n],
            *params,
            10.0,
            output,
            stream=get_stream(output.device),
            implementation_index=implementation_index,
        )
        return output.cpu()

    split, regular = project(4), project(5)
    assert torch.equal(split[:24], regular[:24])
    assert torch.equal(split[24:], regular[30:34])
