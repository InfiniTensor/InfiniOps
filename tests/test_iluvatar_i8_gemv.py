import infini.ops
import pytest
import torch

from tests.utils import cuda_family_platform, get_stream

pytestmark = pytest.mark.iluvatar


def reference(x, weight, scale):
    xs = (x.float().abs().amax(-1, keepdim=True) * (1.0 / 127.0)).clamp_min(1e-8)
    q = (x.float() / xs).round().clamp(-127, 127).int()
    acc = q @ weight.int().T
    return (acc.float() * xs * scale).bfloat16()


@pytest.mark.parametrize(
    "m,n,k", [(1, 9, 12), (3, 15, 100), (16, 129, 4096), (17, 32, 256)]
)
def test_i8_gemv(device, m, n, k):
    op = getattr(infini.ops, "I8Gemv", None)

    if device != "cuda" or op is None or cuda_family_platform(op) != "iluvatar":
        pytest.skip("requires I8Gemv on Iluvatar")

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

    weight = torch.randint(-128, 128, (n, k), generator=rng, dtype=torch.int8)
    scale = torch.rand(1, n, generator=rng) / 8192
    if m > 3:
        # Isolate both the reciprocal tie and FP32 multiply order.
        weight[:2].zero_()
        weight[0, 1] = 1
        weight[1, 0] = 125
        scale[0, :2] = torch.tensor([1.0, 0.00037])
        # (15875 * sx) * sw rounds to 0x3e02, (sx * sw) * 15875 to 0x3e01.
        assert reference(x[3:4], weight[:2], scale[:, :2])[0, 1].item() == 0.126953125

    args = [t.to(device) for t in (x, weight, scale)]
    workspace = torch.empty(m * (k + 4), dtype=torch.uint8, device=device)
    out = torch.empty(m, n, dtype=x.dtype, device=device)

    def run(y, buffer):
        infini.ops.i8_gemv(y, *args, workspace=buffer, stream=get_stream(device))

    run(out, workspace)
    torch.testing.assert_close(out.cpu(), reference(x, weight, scale), rtol=0, atol=0)

    with pytest.raises((ValueError, RuntimeError)):
        run(out, workspace[:-1])

    with pytest.raises(ValueError):
        run(out, workspace.float())

    with pytest.raises((ValueError, RuntimeError)):
        run(args[0].flatten()[: m * n].view(m, n), workspace)
