"""Test-only first-order autograd adapter. Uses CUDA tensors and the installed SDK."""
import ctypes as ct
import os
import torch
from torch.autograd.function import once_differentiable

lib = ct.CDLL(os.environ["RMS_TEST_LIB"])
lib.hits.restype = ct.c_ulonglong
lib.call_rms.argtypes = [ct.c_int64] * 3 + [ct.c_float, ct.c_int] + [ct.c_void_p] * 8 + [ct.c_size_t, ct.c_int]
bf = torch.bfloat16


def hits():
    return tuple(lib.hits(i) for i in range(4))


def scratch(x, dw):
    l, c = x.shape
    if dw is None or l <= 1024:
        return None
    return torch.empty(((l + 255) // 256, c), dtype=torch.float, device=x.device)


def submit(x, w, r, y, mode=0, eps=1e-6, dy=None, dw=None, tmp=None,
           repeat=1, stream=None):
    if stream is None:
        stream = torch.cuda.current_stream().cuda_stream
    args = [t.data_ptr() if t is not None else None for t in (x, w, r, y, dy, dw, tmp)]
    rc = lib.call_rms(*x.shape, x.stride(0), eps, mode, stream, *args,
                      tmp.nbytes if tmp is not None else 0, repeat)
    if rc < 0:
        raise RuntimeError("provider error after selection")
    return rc == 1


class TrainingNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps, mode):
        if (x.dtype != bf or w.dtype != bf or x.device != torch.device("cuda:0")
                or w.device != x.device or x.ndim != 2 or x.stride(1) != 1
                or w.shape != (x.shape[1],) or not w.is_contiguous()):
            raise ValueError("expected CUDA BF16 rows and a dense channel vector")
        y = torch.empty_like(x, memory_format=torch.contiguous_format)
        r = torch.empty(x.shape[0], dtype=torch.float, device=x.device)
        if not submit(x, w, r, y, mode, eps):
            raise ValueError("unqualified forward")
        ctx.save_for_backward(x, w, r)
        ctx.eps, ctx.mode = eps, mode
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, w, r = ctx.saved_tensors
        dx = torch.empty_like(x, memory_format=torch.contiguous_format)
        dw = torch.empty_like(w) if ctx.needs_input_grad[1] else None
        if not submit(x, w, r, dx, ctx.mode, ctx.eps, dy.contiguous(), dw, scratch(x, dw)):
            raise ValueError("unqualified backward")
        return dx, dw, None, None


def reference(x, w, eps, mode):
    r = (x.float().square().mean(-1) + eps).rsqrt()
    u = x.float() * r[:, None]
    return ((u * (1 + w.float())).bfloat16() if mode else u.bfloat16() * w), r


def matrix():
    torch.manual_seed(248)
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    for l, c, pad in [(2, 4, 0), (3, 7, 5), (7, 40, 4), (128, 128, 0),
                      (256, 1024, 0), (1024, 2048, 0), (1025, 129, 1),
                      (2048, 4096, 0), (17, 5120, 0)]:
        for mode in [0, 1]:
            for i, stream in enumerate([s1, s2]):
                with torch.cuda.stream(stream):
                    def data(*shape):
                        return torch.randint(-8, 9, shape, device="cuda").to(bf) / 16
                    storage = data(l, c + pad)
                    x = storage[:, :c].requires_grad_()
                    w = data(c).requires_grad_()
                    dy = data(l, c) / 32
                    original = [t.detach().clone() for t in (storage, w, dy)]
                    expected, stats = reference(x, w, 1e-6, mode)
                    gx, = torch.autograd.grad(expected, (x,), dy)
                    # The contract reduces an FP32 product for dw even in STD.
                    u = x.float() * stats[:, None]
                    gw = (dy.float() * (u if mode else u.bfloat16())).sum(0).bfloat16()
                    y, r = torch.empty_like(expected), torch.empty_like(stats)
                    dx, dw = torch.empty_like(y), torch.empty_like(w)
                    tmp = scratch(x, dw)
                    assert submit(x, w, r, y, mode, repeat=1-i)
                    assert submit(x, w, r, dx, mode, dy=dy, dw=dw, tmp=tmp, repeat=1-i)
                    for name, a, b in zip(("r", "y", "dx", "dw"), (r, y, dx, dw),
                                            (stats, expected, gx, gw)):
                        torch.testing.assert_close(a, b, rtol=0, atol=1e-5 if name == "r" else .004)
                    for a, b in zip((storage, w, dy), original):
                        assert torch.equal(a, b)
                    stream.synchronize()
            with torch.cuda.stream(s2):
                z = TrainingNorm.apply(x, w.detach(), 1e-6, mode)
                only_dx, = torch.autograd.grad(z, (x,), dy)
                assert torch.equal(dx, only_dx) and torch.equal(z, y)
                print("PASS", l, c, pad, mode, "max_abs", *(
                    (a.float()-b.float()).abs().max().item()
                    for a, b in zip((r, y, dx, dw), (stats, expected, gx, gw))))
                s2.synchronize()

    with torch.cuda.stream(s1):
        x = torch.full((1025, 32), .25, device="cuda", dtype=bf)
        w, y = x[0].clone(), torch.full_like(x, -7)
        r = torch.ones(1025, device="cuda")
        dw = w.clone()
        assert not submit(x, w, r, y, stream=0)
        assert not submit(x, w, r, x)
        assert not submit(x, w, r, y, mode=2)
        assert not submit(x, w, r, y, eps=0)
        assert not submit(x.expand(2, *x.shape)[0, :1].expand_as(x), w, r, y)
        assert not submit(x, w, r, y, dy=x, dw=dw)
        assert not submit(x, w, r, y, dy=x, dw=dw, tmp=x)
        wide = torch.zeros((1, 5121), device="cuda", dtype=bf)
        assert not submit(wide, wide[0], r[:1], wide.clone())
        assert torch.all(y == -7) and torch.all(x == .25) and torch.all(r == 1)
        # Saved statistics deliberately differ from recomputing the forward.
        assert submit(x, w, r, y, dy=x)
        assert torch.all(y == .05859375)
        print("PASS rejections, untouched outputs and independent saved-r witness", hits())


if __name__ == "__main__":
    matrix()
