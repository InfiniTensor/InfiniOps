"""Exercise the registered eight-way peer group, including repeated calls."""

from concurrent.futures import ThreadPoolExecutor

import infini.ops
import pytest
import torch


@pytest.mark.parametrize("rows", [4, 16])
def test_moore_peer_rms(device, rows):
    op = getattr(infini.ops, "MusaFusedAllreduceResidualRmsNormNoRaw", None)
    if (
        str(device).split(":")[0] != "musa"
        or op is None
        or not op.active_implementation_indices("musa")
        or torch.musa.device_count() != 8
    ):
        pytest.skip("Requires an isolated eight-device Moore TP group")
    signals = [
        torch.zeros(768, device=f"musa:{rank}", dtype=torch.int32) for rank in range(8)
    ]
    for rank in range(8):
        torch.musa.synchronize(rank)
    with pytest.raises(ValueError):
        infini.ops.PeerRmsGroup(signals[:7])
    group = infini.ops.PeerRmsGroup(signals)
    api = infini.ops.musa_fused_allreduce_residual_rms_norm_no_raw
    generator = torch.Generator().manual_seed(83)
    data = torch.randn((8, rows, 8192), generator=generator).bfloat16()
    res = torch.randn((rows, 8192), generator=generator).bfloat16()
    weight = torch.randn(8192, generator=generator).bfloat16()
    total = torch.zeros((rows, 8192))
    for rank in range(8):
        total += data[rank].float()
    reduced = total.bfloat16()

    def run(rank):
        with torch.musa.device(rank):
            stream = torch.musa.Stream()
            with torch.musa.stream(stream):
                dst = f"musa:{rank}"
                x, r, w = (t.to(dst) for t in (data[rank], res, weight))
                y, updated = torch.empty_like(x), torch.empty_like(x)
                expected, skip = reduced.to(dst), r.clone()
                infini.ops.fused_add_rms_norm(
                    expected, skip, w, 1e-6, stream=stream.musa_stream
                )
                with pytest.raises(ValueError, match="Unregistered"):
                    api(x, r, w, 1e-6, 2**60, y, updated, stream=stream.musa_stream)
                comm = group.comm_id(rank)
                with pytest.raises(ValueError, match="Overlapping"):
                    api(x, r, w, 1e-6, comm, x, updated, stream=stream.musa_stream)
                for index in (None, 0):
                    api(
                        x,
                        r,
                        w,
                        1e-6,
                        comm,
                        y,
                        updated,
                        stream=stream.musa_stream,
                        implementation_index=index,
                    )
                    stream.synchronize()
                    for actual, ref in ((y, expected), (updated, skip)):
                        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
                for actual, ref in ((x, data[rank]), (r, res), (w, weight)):
                    torch.testing.assert_close(actual.cpu(), ref, rtol=0, atol=0)

    with ThreadPoolExecutor(max_workers=8) as workers:
        list(workers.map(run, range(8)))
