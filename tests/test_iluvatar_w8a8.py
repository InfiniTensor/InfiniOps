import infini.ops
import pytest
import torch

from tests.utils import cuda_family_platform, get_stream

pytestmark = pytest.mark.iluvatar


def require_iluvatar(device, name):
    op = getattr(infini.ops, name, None)
    if device != "cuda" or op is None or cuda_family_platform(op) != "iluvatar":
        pytest.skip(f"requires {name} on Iluvatar")


@pytest.mark.parametrize("width", [132, 4096])
@pytest.mark.parametrize("with_bias", [False, True])
def test_i8_gemm(device, width, with_bias):
    require_iluvatar(device, "I8Gemm")
    a = (torch.arange(3 * width) % 255 - 127).to(torch.int8).view(3, width)
    w = (torch.arange(17 * width) % 13 - 6).to(torch.int8).view(17, width)
    sx = torch.tensor([[1.0], [0.5], [0.25]])
    sw = torch.arange(1, 18).float().view(17, 1) / 32
    ref = (a.float() @ w.float().T) * sx * sw.T
    bias = torch.full((1, 17), 2.0, device=device).expand(3, 17) if with_bias else None
    out = torch.empty_like(ref, device=device)
    infini.ops.i8_gemm(
        out,
        a.to(device),
        sx.to(device),
        w.to(device).T,
        sw.to(device),
        bias,
        stream=get_stream(device),
    )
    torch.testing.assert_close(out.cpu(), ref + (2 if with_bias else 0), rtol=0, atol=0)


def test_i8_gemm_bf16_tiled(device):
    require_iluvatar(device, "I8Gemm")
    # Cover multiple 16x64 TN tiles, with the same FP32 scale order as the kernel.
    m, n, k = 32, 128, 4096
    gen = torch.Generator().manual_seed(831)
    a = torch.randint(-128, 128, (m, k), dtype=torch.int8, generator=gen)
    w = torch.randint(-128, 128, (n, k), dtype=torch.int8, generator=gen)
    sx = torch.rand(m, 1, generator=gen) / 128
    sw = torch.rand(n, 1, generator=gen) / 128
    ref = ((a.int() @ w.int().T).float() * sx * sw.T).bfloat16()
    out = torch.empty_like(ref, device=device)
    infini.ops.i8_gemm(
        out,
        a.to(device),
        sx.to(device),
        w.to(device).T,
        sw.to(device),
        None,
        stream=get_stream(device),
    )
    assert torch.equal(out.cpu().view(torch.int16), ref.view(torch.int16))


@pytest.mark.parametrize("m", [1, 16, 17, 32])
def test_i8_gemm_bf16_scale_order(device, m):
    require_iluvatar(device, "I8Gemm")
    if pytest.importorskip("ixformer.cuda").cuda_arch != "ivcore11":
        pytest.skip("IVCore11 W8A8 scale order")
    # The first two channels distinguish weight-first, input-first and
    # combined scales at BF16 midpoints even with an exact INT32 dot of 127.
    a = torch.zeros(m, 64, dtype=torch.int8)
    w = torch.zeros(64, 64, dtype=torch.int8)
    a[:, 0], w[:, 0] = 127, 1
    sx = torch.full((m, 1), 0.01)
    sw = torch.ones(64, 1)
    sw[:2, 0] = torch.tensor([1.1411171, 1.2641486])
    args = a.to(device), sx.to(device), w.to(device).T, sw.to(device)
    out = torch.empty(m, 64, dtype=torch.bfloat16, device=device)
    ref = (127 * sw.T) * sx if m <= 16 else (127 * sx) * sw.T
    infini.ops.i8_gemm(out, *args, None, stream=get_stream(device))
    assert torch.equal(out.cpu(), ref.bfloat16())

    # A broadcast bias selects the existing combined-scale epilogue.
    bias = torch.zeros(1, 64, dtype=out.dtype, device=device).expand_as(out)
    infini.ops.i8_gemm(out, *args, bias, stream=get_stream(device))
    assert torch.equal(out.cpu(), (127 * (sx * sw.T)).bfloat16())


@pytest.mark.parametrize("m", [16, 17])
def test_i8_gemm_bf16_scale_overflow(device, m):
    require_iluvatar(device, "I8Gemm")
    # The first multiplication overflows, but the two scales cancel.
    x = torch.full((m, 64), 127, dtype=torch.int8, device=device)
    w = torch.full((64, 64), 127, dtype=torch.int8, device=device)
    exp = -115 if m <= 16 else 115
    sx = torch.full((m, 1), 2.0**exp, device=device)
    sw = torch.full((64, 1), 2.0**-exp, device=device)
    out = torch.empty(m, 64, dtype=torch.bfloat16, device=device)
    infini.ops.i8_gemm(out, x, sx, w.T, sw, None, stream=get_stream(device))
    assert torch.equal(out.cpu(), torch.full((m, 64), 64 * 127**2, dtype=out.dtype))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("h,p", [(69, 37), (4096, 128)])
def test_moe_w8_a8(device, dtype, h, p):
    require_iluvatar(device, "MoeW8A8")
    # One nonzero channel gives an analytic reference through both symmetric
    # quantizers. Cover zero activations, masked routes and nonuniform weights.
    x = torch.zeros(3, h, dtype=dtype)
    x[0, 0], x[1, 0] = 127, -127
    w13 = torch.zeros(3, h, 2 * p, dtype=torch.int8)
    w13[:, 0, 0] = 1
    w13[:, 0, p] = torch.arange(1, 4)
    w2 = torch.zeros(3, p, h, dtype=torch.int8)
    w2[:, 0] = torch.arange(h) % 3 - 1
    s13 = torch.full((3, 2 * p, 1), 1 / 127)
    s2 = torch.ones(3, h, 1)
    ids = torch.tensor([[2, 0, -1], [1, 0, 3], [1, 2, 0]], dtype=torch.int32)
    weights = torch.tensor([[0.5, 0.25, 0.25], [0.5, 0.5, 1], [1.0, 0, 0]])
    args = [t.to(device) for t in (x, w13, w2, s13, s2, weights, ids)]
    out = torch.empty_like(args[0])
    workspace = torch.empty(100 + 9 * (7 * p + 3 * h), device=device, dtype=torch.uint8)

    def run(buffer):
        infini.ops.moe_w8_a8(out, *args, stream=get_stream(device), workspace=buffer)

    with pytest.raises((ValueError, RuntimeError)):
        run(workspace[:1])
    run(workspace)
    ref = torch.tensor([1.75, 1.5, 0]) * torch.tensor([1.0, -1.0, 0]).sigmoid()
    torch.testing.assert_close(
        out.cpu().float(), ref[:, None] * w2[0, 0], atol=0.008, rtol=0
    )


@pytest.mark.parametrize("p", [96, 257])
def test_moe_w8_a8_activation(device, p):
    require_iluvatar(device, "MoeW8A8")
    # The last channel sets the scale. Only the numerator is narrowed to BF16
    # before INT8 conversion. This gives -37, versus -36 for either uniform precision.
    x = torch.zeros(3, 4, dtype=torch.bfloat16)
    x[0, 0] = 127
    w13 = torch.zeros(1, 4, 2 * p, dtype=torch.int8)
    w13[0, 0, 0], w13[0, 0, p - 1] = -5, 5
    w13[0, 0, p], w13[0, 0, -1] = 4, 4
    w2 = torch.zeros(1, p, 4, dtype=torch.int8)
    w2[0, 0] = 1
    s13 = torch.full((1, 2 * p, 1), 1 / (4 * 127))
    # The second row gives BF16(52 * 46) = 2400 and peak 80 * 60 = 4800.
    # Multiplying by the FP32 reciprocal yields 63.499996, division 63.5.
    x[1, 1] = 127
    w13[0, 1, 1], w13[0, 1, 2] = 52, 80
    w13[0, 1, p + 1], w13[0, 1, p + 2] = 46, 60
    s13[0, [1, 2, p + 1, p + 2]] = 1 / 127
    w2[0, 1] = 1
    s2 = torch.ones(1, 4, 1)
    weights = torch.ones(3, 1)
    ids = torch.zeros(3, 1, dtype=torch.int32)
    args = [t.to(device) for t in (x, w13, w2, s13, s2, weights, ids)]
    out = torch.empty_like(args[0])
    workspace = torch.empty(100 + 15 * p, device=device, dtype=torch.uint8)
    infini.ops.moe_w8_a8(out, *args, stream=get_stream(device), workspace=workspace)
    expected = torch.zeros_like(x)
    expected[0] = -37 * torch.nn.functional.silu(torch.tensor(1.25)) / 127
    expected[1] = 63 * (4800 / 127)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_moe_w8_a8_input_rounding(device, dtype):
    require_iluvatar(device, "MoeW8A8")
    # Exercise the second 256-column tile, where the input is reloaded.
    h = 257
    x = torch.zeros(1, h, dtype=dtype)
    w13 = torch.zeros(1, h, 2, dtype=torch.int8)
    if dtype == torch.bfloat16:
        # BF16(1.125 * 30.75) = 34.5 rounds to 34. Skipping BF16 gives 35.
        x[0, 0], x[0, -1] = 4.125, 1.125
        w13[0, -1, 0], w13[0, 0, 1] = 1, 1
        s13 = (127 / 4.125) / torch.tensor([34.0, 127.0]).view(1, 2, 1)
        expected = torch.tensor(1.0).sigmoid()
    else:
        # FP16 retains the minimum 1e-8 scale in the projection as well.
        x[0, 0] = 2**-22
        w13[0, 0] = 127
        s13 = torch.full((1, 2, 1), 4096.0)
        gate = torch.tensor(24 * 127 * 1e-8 * 4096, dtype=dtype).float()
        expected = torch.nn.functional.silu(gate) * gate
    w2 = torch.ones(1, 1, h, dtype=torch.int8)
    s2 = torch.ones(1, h, 1)
    weights = torch.ones(1, 1)
    ids = torch.zeros(1, 1, dtype=torch.int32)
    args = [t.to(device) for t in (x, w13, w2, s13, s2, weights, ids)]
    out = torch.empty_like(args[0])
    workspace = torch.empty(32 + 3 * h, device=device, dtype=torch.uint8)
    infini.ops.moe_w8_a8(out, *args, stream=get_stream(device), workspace=workspace)
    torch.testing.assert_close(
        out.cpu(), expected.to(dtype).expand_as(x), rtol=0, atol=0
    )


@pytest.mark.parametrize("rows", [1, 2])
def test_moe_w8_a8_projection_overflow(device, rows):
    require_iluvatar(device, "MoeW8A8")
    # The INT32 dot 127**2 overflows FP32 when multiplied by 2**115,
    # but both scales together keep the projected result finite.
    single = rows == 1
    x = torch.full((rows, 1), 127 if single else 127.0 * 2**115, dtype=torch.bfloat16)
    w13 = torch.full((1, 1, 2), 1 if single else 127, dtype=torch.int8)
    w2 = torch.full((1, 1, 1), 127 if single else 1, dtype=torch.int8)
    s13 = torch.full((1, 2, 1), 1 / 127 if single else 2.0**-115)
    s2 = torch.full((1, 1, 1), 2.0**115 if single else 1.0)
    weights = torch.ones(rows, 1)
    ids = torch.zeros(rows, 1, dtype=torch.int32)
    args = [t.to(device) for t in (x, w13, w2, s13, s2, weights, ids)]
    out = torch.empty_like(args[0])
    workspace = torch.empty(64, device=device, dtype=torch.uint8)
    infini.ops.moe_w8_a8(out, *args, stream=get_stream(device), workspace=workspace)
    if single:
        expected = torch.tensor(1.0).sigmoid() * 127 * 2.0**115
    else:
        expected = torch.tensor(127**2, dtype=torch.bfloat16).float().square()
    torch.testing.assert_close(
        out.cpu(), expected.to(x.dtype).expand_as(x), rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "m,k,h,p", [(16, 1, 64, 32), (34, 3, 4096, 96), (34, 3, 320, 128)]
)
def test_moe_w8_a8_grouped_matches_two_rows(device, m, k, h, p):
    require_iluvatar(device, "MoeW8A8")
    # Two-row calls retain the multi-token scaling order and use the
    # ungrouped projection. Include duplicate, masked and partial tiles.
    e = 5
    gen = torch.Generator().manual_seed(833)
    ids = torch.arange(m * k, dtype=torch.int32).view(m, k) % (e - 1)
    if k == 3:
        ids[:, 0] = 0
        ids[::4, 1] = 0
        ids[1::4, 1] = -1
        ids[2::4, 2] = e
    x = torch.randn(m, h, generator=gen).bfloat16()
    x[0].zero_()
    w13 = torch.randint(-128, 128, (e, h, 2 * p), dtype=torch.int8, generator=gen)
    w2 = torch.randint(-128, 128, (e, p, h), dtype=torch.int8, generator=gen)
    s13 = torch.rand(e, 2 * p, 1, generator=gen) / 4096
    s2 = torch.rand(e, h, 1, generator=gen) / 512
    weights = torch.rand(m, k, generator=gen)
    x, w13, w2, s13, s2, weights, ids = [
        t.to(device) for t in (x, w13, w2, s13, s2, weights, ids)
    ]
    workspace = torch.empty(m * k * (8 * p + 4 * h), dtype=torch.uint8, device=device)

    def run(rows, buffer=workspace):
        out = torch.empty_like(x[rows])
        infini.ops.moe_w8_a8(
            out,
            x[rows],
            w13,
            w2,
            s13,
            s2,
            weights[rows],
            ids[rows],
            stream=get_stream(device),
            workspace=buffer,
        )
        return out

    actual = run(slice(None))
    ref = torch.cat([run(slice(i, i + 2)) for i in range(0, m, 2)])
    assert torch.equal(actual.cpu().view(torch.int16), ref.cpu().view(torch.int16))

    # The original BF16 workspace (5760 bytes for 16x1x64x32) has no route table.
    legacy = 4 * (m + m * k) + m * k * (5 * p + 2 * h) + m * h
    workspace[legacy:].fill_(0xA5)
    fallback = run(slice(None), workspace[:legacy])
    assert torch.equal(fallback.cpu().view(torch.int16), ref.cpu().view(torch.int16))
    assert (workspace[legacy:] == 0xA5).all()
    with pytest.raises(ValueError):
        run(slice(None), workspace[: legacy - 1])


@pytest.mark.parametrize("k,n", [(4096, 768), (512, 4096)])
def test_w8_a8_decode(device, k, n):
    require_iluvatar(device, "W8A8Decode")
    if pytest.importorskip("ixformer.cuda").cuda_arch != "ivcore11":
        pytest.skip("IVCore11 ordered decode")
    gen = torch.Generator().manual_seed(915)
    weight = torch.randint(-128, 128, (n, k), dtype=torch.int8, generator=gen)
    sw = torch.rand(n, 1, generator=gen) / 128
    rows = torch.randn(4, k, generator=gen).bfloat16()
    rows[0].zero_()
    rows[1].mul_(1e-10)
    rows[2, :4] = torch.tensor([127.0, -127.0, 2.5, -3.5])
    sx = rows.float().abs().amax(1, keepdim=True) * (1.0 / 127.0)
    multiplier = sx.clamp_min(1e-8).reciprocal().bfloat16()
    packed = (rows * multiplier).float().round().clamp(-127, 127).int()
    expected = ((packed @ weight.int().T).float() * sw.T * sx).bfloat16()
    w, scale = weight.to(device), sw.to(device)
    for x, ref in zip(rows.split(1), expected.split(1)):
        out = torch.empty_like(ref, device=device)
        infini.ops.w8_a8_decode(out, x.to(device), w, scale, stream=get_stream(device))
        assert torch.equal(out.cpu().view(torch.int16), ref.view(torch.int16))


def test_w8_a8_decode_rejects_non_target(device):
    require_iluvatar(device, "W8A8Decode")
    # Even a valid shape must be rejected on architectures using unordered scaling.
    rows = 2 if pytest.importorskip("ixformer.cuda").cuda_arch == "ivcore11" else 1
    out = torch.empty(rows, 768, device=device, dtype=torch.bfloat16)
    x = torch.zeros(rows, 4096, device=device, dtype=out.dtype)
    w = torch.zeros(768, 4096, device=device, dtype=torch.int8)
    scale = torch.ones(768, 1, device=device)
    with pytest.raises((RuntimeError, ValueError)):
        infini.ops.w8_a8_decode(out, x, w, scale, stream=get_stream(device))
