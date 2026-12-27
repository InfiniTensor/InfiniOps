import infini.ops
import pytest
import torch

from tests.utils import cuda_family_platform, get_stream

pytestmark = pytest.mark.iluvatar


def reference(x, packed, scale):
    blocks = packed.view(packed.size(0), -1, 16)
    weights = torch.cat(((blocks << 4) >> 4, blocks >> 4), dim=-1).flatten(1)
    xs = (x.float().abs().amax(-1, keepdim=True) * (1.0 / 127.0)).clamp_min(1e-8)
    q = (x.float() / xs).round().clamp(-127, 127).to(torch.int32)
    acc = q @ weights.int().T

    return (acc.float() * xs * (scale * 18)).bfloat16()


@pytest.mark.parametrize(
    "m,n,k", [(1, 9, 32), (3, 15, 96), (16, 129, 4096), (17, 32, 256)]
)
def test_i4_gemv(device, m, n, k):
    op = getattr(infini.ops, "I4Gemv", None)

    if device != "cuda" or op is None or cuda_family_platform(op) != "iluvatar":
        pytest.skip("requires I4Gemv on Iluvatar")

    rng = torch.Generator().manual_seed(42)
    x = torch.randn(m, k, generator=rng).bfloat16()
    x[0, :7] = torch.tensor([127, -0.5, 0.5, -1.5, 1.5, -2.5, 2.5])

    if m >= 3:
        x[1].zero_()
        x[2].mul_(1e-7)

    if m > 3:
        # Multiplying by the FP32 reciprocal gives ±64. A direct division
        # for the row scale instead gives ±63 for these exact BF16 values.
        x[3].zero_()
        x[3, :3] = torch.tensor([2.734375, 1.3671875, -1.3671875])

    packed = torch.randint(-128, 128, (n, k // 2), generator=rng, dtype=torch.int8)
    scale = torch.rand(1, n, generator=rng) / 8192
    args = [t.to(device) for t in (x, packed, scale)]
    workspace = torch.empty(m * (k + 4), dtype=torch.uint8, device=device)
    out = torch.empty(m, n, dtype=x.dtype, device=device)

    def run(y, buffer):
        infini.ops.i4_gemv(y, *args, workspace=buffer, stream=get_stream(device))

    run(out, workspace)
    torch.testing.assert_close(out.cpu(), reference(x, packed, scale), rtol=0, atol=0)

    with pytest.raises((ValueError, RuntimeError)):
        run(out, workspace[:-1])

    with pytest.raises(ValueError):
        run(out, workspace.float())

    with pytest.raises((ValueError, RuntimeError)):
        run(args[0].flatten()[: m * n].view(m, n), workspace)
