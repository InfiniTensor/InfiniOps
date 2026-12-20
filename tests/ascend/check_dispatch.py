"""Check HCCL expert dispatch and weighted combine against identity experts."""

import os

import moe_probe
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401 - registers the NPU and HCCL backends


def check(slot, group, rank, world):
    batch, hidden, k = 4, 4096, 8
    rows = world * batch * k
    bf, fp, i = torch.bfloat16, torch.float32, torch.int32

    def empty(n, dtype):
        return torch.empty(n, dtype=dtype, device="npu")

    x = torch.randn(batch, hidden).to(bf).npu()
    ids = ((torch.arange(batch * k) * 17 + rank) % 128).int().view(batch, k).npu()
    active = torch.ones(batch, dtype=torch.bool).npu()
    weights = torch.full((batch, k), 1 / k).npu()
    y = torch.empty_like(x)
    counts = empty(128 // world, torch.int64)
    buffers = [
        x,
        ids,
        active,
        empty((rows, hidden), bf),
        empty(rows, fp),
        empty(rows * 128, i),
        counts,
        empty(128, i),
        empty(1, i),
        empty(rows, fp),
        weights,
        y,
    ]
    stream = torch.npu.current_stream().npu_stream
    try:
        moe_probe.distributed(slot, stream, group, world, -1, *buffers)
    except (RuntimeError, ValueError):
        pass
    else:
        raise AssertionError("invalid rank accepted")
    moe_probe.distributed(slot, stream, group, world, rank, *buffers)
    torch.npu.synchronize()
    torch.testing.assert_close(y.cpu(), x.cpu(), atol=0.03, rtol=0.03)
    dist.all_reduce(counts_sum := counts.sum().reshape(1))
    assert counts_sum.item() == rows
    print("PASS dispatch/combine", rank, slot, flush=True)


if __name__ == "__main__":
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group(backend="hccl")
    backend = dist.group.WORLD._get_backend(torch.device("npu"))
    group = backend.get_hccl_comm_name(rank)
    try:
        for explicit in (False, True):
            check(explicit, group, rank, dist.get_world_size())
    finally:
        dist.destroy_process_group()
