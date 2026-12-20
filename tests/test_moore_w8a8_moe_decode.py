"""Moore W8A8 MoE decode projections and routing at Qwen3-235B TP8 sizes."""
import pytest
import torch

pytest.importorskip("torch_musa")
import infini.ops as ops

from tests.utils import get_stream


@pytest.mark.skipif(not torch.musa.is_available(), reason="Requires a MUSA device")
@pytest.mark.parametrize("batch", [1, 4, 16, 32, 33, 257, 4096])
def test_moore_w8a8_moe_decode(batch):
    torch.manual_seed(137)
    dev = "musa"
    stream = get_stream(dev)
    e, k, h, m = 128, 8, 4096, 192
    pairs = batch * k
    scores, ids = torch.rand((batch, e), device=dev).topk(k)
    ids = ids.int()
    scores = scores / scores.sum(-1, keepdim=True)
    x = torch.randn((batch,h), device=dev).bfloat16()
    packed = torch.empty((pairs,h), device=dev, dtype=x.dtype)
    offsets = torch.empty(e+1, device=dev, dtype=torch.int32)
    inv = torch.empty_like(ids)
    ops.moe_permute(x,ids,None,0,None,packed,offsets,inv,None,None,stream=stream)
    torch.testing.assert_close(packed[inv.long()], x[:,None,:].expand(-1,k,-1))
    assert torch.equal(offsets[1:]-offsets[:-1],torch.bincount(ids.flatten(),minlength=e).int())
    for n,width in ((2*m,h),(h,m)):
        a = torch.randint(-127,128,(pairs,width),device=dev,dtype=torch.int8)
        w = torch.randint(-127,128,(e,n,width),device=dev,dtype=torch.int8)
        sa = torch.rand((pairs,1),device=dev)*0.01
        sw = torch.rand((e,n,1),device=dev)*0.01
        out = torch.empty((pairs,n),device=dev,dtype=torch.bfloat16)
        ops.grouped_int8_scaled_mm(a,w,sa,sw,offsets,out,stream=stream)
        if pairs <= 256:
            grouped = torch.empty_like(out)
            ops._deepseek_v4.moe_grouped_matmul(
                a, w, sw, sa, offsets[1:], 0, grouped, stream=stream
            )
            torch.testing.assert_close(grouped, out, rtol=0, atol=0)
        rows = offsets.cpu().tolist()
        expected = torch.empty_like(out)
        for i,(lo,hi) in enumerate(zip(rows,rows[1:])):
            if hi>lo:
                expected[lo:hi] = (a[lo:hi].float()@w[i].float().T)*sa[lo:hi]*sw[i].T
        torch.testing.assert_close(out,expected,rtol=0.008,atol=1e-5)
    restored = torch.empty_like(x)
    ops.moe_unpermute(out,scores,inv,None,restored,stream=stream)
    expected = (out[inv.long()].float()*scores[:,:,None]).sum(1).bfloat16()
    torch.testing.assert_close(restored,expected,rtol=0.008,atol=0.001)


@pytest.mark.skipif(not torch.musa.is_available(), reason="Requires a MUSA device")
@pytest.mark.parametrize("batch", [1, 4, 16, 32])
def test_moore_router_and_aligned_blocks(batch):
    torch.manual_seed(635)
    stream = get_stream("musa")
    logits = torch.randn(batch, 128).bfloat16()
    logits[0] = 1  # Equal logits select lower expert IDs first.
    scores = torch.empty((batch, 8), device="musa", dtype=torch.float32)
    ids = torch.empty_like(scores, dtype=torch.int32)
    permutation = torch.empty_like(ids)
    ops.topk_softmax(
        logits.to("musa"), None, None, True, scores, ids, permutation, stream=stream
    )
    expected = torch.argsort(logits.float(), descending=True, stable=True)[:, :8]
    assert torch.equal(ids.cpu().long(), expected)
    torch.testing.assert_close(
        scores.cpu(), logits.float().gather(1, expected).softmax(-1)
    )
    assert torch.equal(permutation.cpu(), torch.arange(8 * batch).view(8, batch).T.int())

    routes = 8 * batch
    capacity = min(routes * 16, routes + 129 * 15)
    order = torch.empty(((capacity + 3) // 4 * 4,), device="musa", dtype=torch.int32)
    groups = torch.empty(((capacity + 15) // 16,), device="musa", dtype=torch.int32)
    count = torch.empty((1,), device="musa", dtype=torch.int32)
    ops.moe_align_block_size(ids, None, 129, 16, order, groups, count, stream=stream)
    padded, experts = [], []
    for i in range(128):
        rows = (expected.flatten() == i).nonzero().flatten().tolist()
        padded.extend(rows + [routes] * (-len(rows) % 16))
        experts.extend([i] * ((len(rows) + 15) // 16))
    assert count.item() == len(padded)
    assert order[: len(padded)].tolist() == padded
    assert groups[: len(experts)].tolist() == experts


@pytest.mark.skipif(not torch.musa.is_available(), reason="Requires a MUSA device")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_moore_cast_signed_activation_codes(dtype):
    # Include negative codes and the entire signed range before dequantization.
    codes = torch.arange(-128, 128, dtype=torch.int32).to(torch.int8).view(8, 32)
    src = codes.to("musa")
    dst = torch.empty_like(src, dtype=dtype)
    ops.cast(src, dst, stream=get_stream("musa"))
    torch.testing.assert_close(dst.cpu(), codes.to(dtype), rtol=0, atol=0)


@pytest.mark.skipif(not torch.musa.is_available(), reason="Requires a MUSA device")
@pytest.mark.parametrize("width", [192, 1024, 4096])
def test_moore_token_quantization(width):
    torch.manual_seed(5181)
    rows = torch.randn((129, width)).bfloat16()
    rows[0] = 0
    rows[1, -1] = -1024
    codes = torch.empty(rows.shape, dtype=torch.int8, device="musa")
    scales = torch.empty((len(rows), 1), dtype=torch.float32, device="musa")
    src = rows.to("musa")
    ops.per_channel_quant_i8(src, codes, scales, stream=get_stream("musa"))
    ref = rows.float().abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
    torch.testing.assert_close(scales.cpu(), ref, rtol=1e-6, atol=1e-18)
    # Allow either neighbor when CPU and GPU division straddle a half-step.
    assert (codes.cpu().float() - rows.float() / ref).abs().max() <= 0.50002


@pytest.mark.skipif(not torch.musa.is_available(), reason="Requires a MUSA device")
@pytest.mark.parametrize("rows", [4, 32, 128, 2056, 32768])
def test_moore_w8a8_activation_and_residual(rows):
    torch.manual_seed(827)
    stream = get_stream("musa")
    x = torch.randn((rows, 384), device="musa").bfloat16()
    y = torch.empty((rows, 192), device="musa", dtype=x.dtype)
    ops.silu_and_mul(x, y, stream=stream)
    gate, up = x.float().chunk(2, -1)
    ref = (torch.nn.functional.silu(gate) * up).bfloat16()
    torch.testing.assert_close(y, ref, rtol=0.008, atol=1e-6)
    codes = torch.randn((rows, 4096), device="musa")
    scale = torch.randn((rows, 1), device="musa")
    scaled = torch.empty_like(codes)
    ops.mul(codes, scale, scaled, stream=stream)
    torch.testing.assert_close(scaled, codes * scale, rtol=0, atol=0)


@pytest.mark.skipif(not torch.musa.is_available(), reason="Requires a MUSA device")
@pytest.mark.parametrize("tokens", [4, 16, 32, 33, 257, 4096])
def test_moore_qwen_routed_quantization(tokens):
    torch.manual_seed(1723)
    dev = "musa"
    stream = get_stream(dev)
    x = torch.randn((tokens, 4096), device=dev).bfloat16()
    x[0] = 0
    ids = torch.rand((tokens, 128), device=dev).topk(8).indices.int()
    routes = ids.numel()
    codes = torch.empty((routes, 4096), device=dev, dtype=torch.int8)
    inverse = torch.empty(routes, device=dev, dtype=torch.int32)
    ends = torch.empty(128, device=dev, dtype=torch.int32)
    scales = torch.empty(routes, device=dev, dtype=torch.float32)
    ops._deepseek_v4.moe_init_routing_quant_v2_cumulative(
        x, ids, codes, inverse, ends, scales, stream=stream
    )
    counts = ids.cpu().flatten().bincount(minlength=128)
    assert torch.equal(ends.cpu(), counts.cumsum(0).int())
    order = inverse.cpu().long()
    assert torch.equal(order.sort().values, torch.arange(routes))
    assert torch.equal(torch.arange(128).repeat_interleave(counts)[order], ids.cpu().flatten().long())
    ref = torch.empty_like(codes[:tokens])
    scale_ref = torch.empty((tokens, 1), device=dev, dtype=torch.float32)
    ops.per_channel_quant_i8(x, ref, scale_ref, stream=stream)
    order = inverse.long().view(tokens, 8)
    for lane in range(8):
        assert torch.equal(codes[order[:, lane]], ref)
        assert torch.equal(scales[order[:, lane]], scale_ref[:, 0])


@pytest.mark.skipif(not torch.musa.is_available(), reason="Requires a MUSA device")
@pytest.mark.parametrize("rows", [4, 32, 128, 257, 32768])
def test_moore_silu_and_mul_per_block_quant_qwen(rows):
    torch.manual_seed(731)
    dev = "musa"
    stream = get_stream(dev)
    x = torch.randn((rows, 384), device=dev).bfloat16()
    x[0] = 0
    x[-1, 0] = 512
    y = torch.empty((rows, 192), device=dev, dtype=torch.int8)
    scales = torch.empty((rows, 1), device=dev)
    ops.silu_and_mul_per_block_quant(x, None, 192, torch.int8, False, y, scales, stream=stream)
    act = torch.empty_like(y, dtype=torch.bfloat16)
    ref = torch.empty_like(y)
    ref_scale = torch.empty_like(scales)
    ops.silu_and_mul(x, act, stream=stream)
    ops.per_channel_quant_i8(act, ref, ref_scale, stream=stream)
    torch.testing.assert_close(y, ref, rtol=0, atol=0)
    torch.testing.assert_close(scales, ref_scale, rtol=0, atol=0)


@pytest.mark.skipif(not torch.musa.is_available(), reason="Requires a MUSA device")
@pytest.mark.parametrize("group", [64, 128])
@pytest.mark.parametrize("transpose", [True, False])
def test_moore_silu_and_mul_per_block_quant_groups(group, transpose):
    torch.manual_seed(76)
    dev = "musa"
    x = torch.randn(17, 6 * group).bfloat16()
    x[0] = 0
    y = torch.empty((17, 3 * group), device=dev, dtype=torch.int8)
    scales = torch.empty((3, 17), device=dev).T if transpose else torch.empty((17, 3), device=dev)
    src = x.to(dev)
    ops.silu_and_mul_per_block_quant(
        src, group_size=group, quant_dtype=torch.int8,
        is_scale_transposed=transpose, output=y, scales=scales, stream=get_stream(dev)
    )
    gate, up = x.float().chunk(2, -1)
    ref = (torch.nn.functional.silu(gate) * up).reshape(17, 3, group)
    ref_scale = (ref.abs().amax(-1) / 127).clamp_min(torch.finfo(torch.float32).eps)
    torch.testing.assert_close(scales.cpu(), ref_scale, rtol=2e-6, atol=1e-12)
    assert (y.cpu().view_as(ref).float() - ref / ref_scale[..., None]).abs().max() < 0.5001
