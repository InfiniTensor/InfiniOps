"""Optional HCU wheel differential. Set INFINI_HCU_QUANT_LIBRARY to run."""

import ctypes
import os
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not os.getenv("INFINI_HCU_QUANT_LIBRARY"), reason="requires DTK HIPC provider"
)


def call(moe, args, tensors):
    import deepgemm
    import lightop

    assert deepgemm and lightop
    lib = ctypes.CDLL(os.environ["INFINI_HCU_QUANT_LIBRARY"])
    fn = lib.infiniops_hcu_w4a8_moe if moe else lib.infiniops_hcu_w8a8
    fn.restype = ctypes.c_char_p
    ptr = ctypes.c_void_p
    result = fn(
        torch.cuda.current_device(),
        ptr(torch.cuda.current_stream().cuda_stream),
        *args,
        *(ptr(t.data_ptr()) if t is not None else None for t in tensors),
    )
    if result:
        raise RuntimeError(result.decode())


def quant(x):
    scale = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-7) / 127
    return (x.float() / scale).round().to(torch.int8), scale


def linear(q, w, s):
    return ((q[0].float() @ w.float().T) * q[1] * s.flatten()).bfloat16()


@pytest.mark.parametrize(
    "m,k,n",
    [
        (1, 5120, 1280),
        (7, 1280, 4096),
        (32, 1024, 5120),
        (512, 5120, 512),
        (32, 6144, 25600),
    ],
)
def test_dense(m, k, n):
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
        w = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
        s = torch.rand(n, device="cuda") / 1000
        y = torch.empty((m, n), device="cuda", dtype=x.dtype)
        if m > 1:
            x[0].zero_()
        call(False, [m, k, n], [x, w, s, y])
        torch.testing.assert_close(y, linear(quant(x), w, s), atol=0.001, rtol=0.008)


def pack(w):
    import deepgemm

    return deepgemm.pack_w4a8_moe_hipc_weight(
        ((w[..., ::2] << 4) | (w[..., 1::2] & 15)).contiguous()
    )


def guard(s):
    padded = torch.zeros(s.numel() + 524288, device=s.device)
    dst = padded[: s.numel()].view(s.shape + (1,))
    dst.copy_(s.unsqueeze(-1) / 16)
    return dst


@pytest.mark.parametrize(
    "m,shared,empty",
    [(1, False, True), (32, False, False), (7, True, True), (512, True, False)],
)
def test_expert(m, shared, empty):
    import lightop

    h, i, k, e = 5120, 2304, 6, 4
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn(m, h, dtype=torch.bfloat16, device="cuda")
        ids = torch.arange(k, dtype=torch.int32, device="cuda").repeat(m, 1)
        ids[::2, 0] += 10
        if empty:
            ids += 10
        weights = torch.rand(m, k, device="cuda").softmax(-1)
        raw = [
            torch.randint(-8, 8, (e, n, d), dtype=torch.int8, device="cuda")
            for n, d in [(2 * i, h), (h, i)]
        ]
        scales = [torch.rand(e, w.shape[1], device="cuda") / 200 for w in raw]
        packed = [pack(v) for v in raw]
        w = (
            torch.randint(-127, 128, (3, i * h), dtype=torch.int8, device="cuda")
            if shared
            else None
        )
        s = torch.rand(2 * i + h, device="cuda") / 2000 if shared else None
        out = torch.empty_like(x, dtype=torch.float32)
        call(
            True,
            [m, h, i, k, e, 1, 1, ctypes.c_float(10.0)],
            [
                x,
                ids,
                weights,
                packed[0],
                guard(scales[0]),
                packed[1],
                guard(scales[1]),
                w,
                s,
                out,
            ],
        )
        ref = torch.zeros_like(out)
        q = quant(x)
        for j in range(e + int(shared)):
            if j == e:
                gu = linear(q, w[:2].view(2 * i, h), s[: 2 * i])
                down = w[2].view(h, i)
                scale = s[2 * i :]
                prob = 1
            else:
                gu = linear(q, raw[0][j], scales[0][j])
                down = raw[1][j]
                scale = scales[1][j]
                prob = (weights * (ids == j + 1)).sum(1, keepdim=True)
            a = lightop.fuse_silu_mul_clamp_quant(gu, 10.0)
            ref += prob * linear(a, down, scale).float()
        torch.testing.assert_close(out, ref, atol=0.002, rtol=0.01)
