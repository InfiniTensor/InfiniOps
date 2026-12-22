import infini.ops
import pytest
import torch
from tests.utils import get_stream


@pytest.mark.parametrize("dim,ratio", [(128, 4), (512, 4), (512, 128)])
@pytest.mark.parametrize("start,length", [(0, 17), (3, 22), (123, 15), (127, 131)])
def test_compressor_prefill_vs_decode(device, dim, ratio, start, length):
    ops = getattr(infini.ops, "_deepseek_v4", None)
    if device != "mlu" or not hasattr(ops, "fused_compress_single_kv"):
        pytest.skip("requires the Cambricon paged KV compressor")
    batch = 3
    overlap = ratio == 4
    width = 2 * dim if overlap else dim
    groups = (start + length + ratio - 1) // ratio
    rng = torch.Generator().manual_seed(dim + start + length)
    data = (
        torch.randn(batch, length, 2 * width + 128, generator=rng).bfloat16().to(device)
    )
    positions = torch.arange(start, start + length).repeat(batch, 1)
    valid = positions % ratio == ratio - 1
    slots = torch.where(valid, torch.arange(batch * length).view(batch, length), -1)
    table = (
        torch.arange(batch * groups, dtype=torch.int32).view(batch, groups).to(device)
    )
    ape = torch.randn(ratio, width, generator=rng).to(device)
    gamma = torch.randn(dim, generator=rng).bfloat16().to(device)
    angles = torch.randn(start + length, 32, generator=rng)
    sin, cos = angles.sin().to(device), angles.cos().to(device)
    state = torch.randn(batch * groups, ratio, 2 * width, generator=rng).to(device)
    cache = torch.zeros(batch, length, dim, dtype=torch.bfloat16, device=device)
    ref_state, ref_cache = state.clone(), cache.clone()

    def run(x, pos, dst, buf, out, offsets):
        ops.fused_compress_single_kv(
            x[:, :width],
            x[:, width : 2 * width],
            pos.contiguous().to(device),
            ape,
            gamma,
            sin,
            cos,
            None,
            dst.int().to(device),
            out,
            None,
            1e-6,
            overlap,
            False,
            buf,
            table,
            width,
            ratio,
            offsets,
            0,
            stream=get_stream(x.device),
        )

    offsets = torch.arange(batch + 1, dtype=torch.int32, device=device) * length
    run(data.flatten(0, 1), positions.flatten(), slots.flatten(), state, cache, offsets)
    for t in range(length):
        run(data[:, t], positions[:, t], slots[:, t], ref_state, ref_cache, None)
    assert torch.equal(cache.cpu(), ref_cache.cpu())
    # Only the most recent window is committed by a chunked prefill.
    begin = max(start, start + length - width // dim * ratio)

    def trailing(x):
        return x.cpu().view(batch, groups * ratio, -1)[:, begin : start + length]

    assert torch.equal(trailing(state), trailing(ref_state))
