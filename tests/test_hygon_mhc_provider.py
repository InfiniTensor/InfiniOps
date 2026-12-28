"""Differential test for the optional DAS mHC provider on a rank stream."""

import ctypes as ct
import os

import pytest
import torch


def reference(x, weight, scale, bias):
    flat = x.flatten(1).float()
    z = (flat @ weight.T) * torch.rsqrt(flat.square().mean(1, keepdim=True) + 1e-20)
    a, b, c = (z * scale.repeat_interleave(torch.tensor([4, 4, 16])) + bias).split(
        [4, 4, 16], 1
    )
    comb = c.view(-1, 4, 4).softmax(-1) + 1e-6
    for i in range(20):
        if i:
            comb = comb / (comb.sum(2, keepdim=True) + 1e-6)
        comb = comb / (comb.sum(1, keepdim=True) + 1e-6)
    return a.sigmoid() + 1e-6, b.sigmoid() * 2, comb


def check(name, got, ref, tolerance):
    got, ref = got.float().cpu(), ref.float()
    delta = got - ref
    relative = (delta.norm() / ref.norm().clamp_min(1e-10)).item()
    print(name, "max_abs", delta.abs().max().item(), "relative_l2", relative)
    assert relative < tolerance


def test_shifted_mhc():
    path = os.environ.get("INFINI_HCU_MHC_LIBRARY")
    if not path:
        pytest.skip("set INFINI_HCU_MHC_LIBRARY to the HCU provider .so")
    lib = ct.CDLL(path)
    ptr, integer, real = ct.c_void_p, ct.c_int, ct.c_float
    create, project, boundary, destroy = (
        getattr(lib, "infiniops_hcu_mhc_" + key)
        for key in ("create", "project", "boundary", "destroy")
    )
    create.argtypes = [ptr, integer, ptr, ptr, ptr]
    project.argtypes = [ptr, integer, ptr, ptr, ptr, real, real, integer, ptr]
    boundary.argtypes = [ptr, integer] + [ptr] * 6 + [real, real, integer] + [ptr] * 3
    create.restype = project.restype = boundary.restype = ct.c_char_p
    destroy.argtypes, destroy.restype = [ptr], None
    rng = torch.Generator().manual_seed(12345)

    def rand(*shape):
        return torch.randn(shape, generator=rng)

    def pointers(*tensors):
        return [t.data_ptr() for t in tensors]

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        att, ffn = (rand(24, 20480) / 143 for _ in range(2))
        att_gpu, ffn_gpu = att.cuda(), ffn.cuda()
        plan = ptr()
        error = create(
            ct.byref(plan),
            torch.cuda.current_device(),
            stream.cuda_stream,
            *pointers(att_gpu, ffn_gpu),
        )
        assert not error, error
        try:
            for rows in (1, 7, 32, 127, 512, 1025):
                print("rows", rows, flush=True)
                x = rand(rows, 4, 5120).bfloat16()
                branch = rand(rows, 5120).bfloat16()
                norm = rand(5120).bfloat16()
                sa, sb = torch.tensor([0.5, 0.7, 1.2]), torch.tensor([1.2, 0.9, 0.6])
                ba, bb = rand(24), rand(24)
                inputs = [v.cuda() for v in (x, branch, norm, sa, sb, ba, bb)]
                gx, gb, gn, gsa, gsb, gba, gbb = inputs
                tmp = torch.empty(rows * 24, device="cuda")
                updated, nxt, y = (
                    torch.empty_like(gx),
                    tmp.new_empty((rows, 24)),
                    torch.empty_like(gb),
                )
                error = project(
                    plan, rows, *pointers(gx, gsa, gba), 1e-20, 1e-6, 20, tmp.data_ptr()
                )
                assert not error, error
                error = boundary(
                    plan,
                    rows,
                    *pointers(gx, gb, tmp, gsb, gbb, gn),
                    1e-20,
                    1e-6,
                    20,
                    *pointers(updated, nxt, y),
                )
                assert not error, error
                pre, post, comb = reference(x, att, sa, ba)
                check(
                    "attn",
                    tmp,
                    torch.cat([v.flatten() for v in (pre, post, comb)]),
                    1e-5,
                )
                res = (
                    comb.transpose(1, 2) @ x.float()
                    + post.unsqueeze(-1) * branch[:, None].float()
                ).bfloat16()
                check("residual", updated, res, 0.001)
                # Isolate the next projection from BF16 rounding in the residual.
                a, b, c = reference(updated.cpu(), ffn, sb, bb)
                check("ffn", nxt, torch.cat([a, b, c.flatten(1)], 1), 0.001)
                merged = (pre.unsqueeze(-1) * res.float()).sum(1).bfloat16().float()
                expected = (
                    merged * (merged.square().mean(1, keepdim=True) + 1e-20).rsqrt()
                )
                check("normalized", y, (expected * norm.float()).bfloat16(), 0.005)
        finally:
            stream.synchronize()
            destroy(plan)


if __name__ == "__main__":
    test_shifted_mhc()
