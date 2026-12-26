"""Run with an ATen Ascend SDK and torch_npu.

TASK_QUEUE_ENABLE=0 python3 check.py build/libascend_qk_backward.so 0
"""
import ctypes as ct
import sys

import torch


def reference(g, x, w, c, s, r, mode):
    # Use unequal sine halves. Round both products before the adjoint.
    width = c.size(-1)
    prefix = g[..., :width].float()
    a = (prefix * c[:, None].float()).bfloat16().float()
    b = (prefix * s[:, None].float()).bfloat16().float()
    lo, hi = b.chunk(2, -1)
    dy = g.clone()
    dy[..., :width] = (a + torch.cat((hi, -lo), -1)).bfloat16()
    u = x.float() * r[..., None]
    p = (dy.float() * (1 + w.float()) if mode
         else (dy.float() * w.float()).bfloat16().float())
    proj = (p * u).double().mean(-1, keepdim=True)
    dx = (r[..., None].double() * (p.double() - proj * u.double())).bfloat16()
    product = dy.float() * (u if mode else u.bfloat16().float())
    dw = product.double().sum((0, 1)).bfloat16()
    return dx, dw


class Plan:
    def __init__(self, path, device, shape, mode, rotary):
        self.lib = ct.CDLL(path)
        self.call = self.lib.qk_check
        self.call.restype = ct.c_char_p
        self.call.argtypes = [ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p),
                              ct.POINTER(ct.c_size_t), ct.c_int, ct.c_void_p,
                              ct.c_float, ct.c_int, ct.c_int]
        self.lib.qk_release.argtypes = [ct.c_void_p]
        self.lib.qk_release.restype = None
        self.handle = ct.c_void_p()
        self.shape = (ct.c_size_t * 7)(*shape)
        self.device = device.index
        self.mode, self.rotary = mode, rotary

    def invoke(self, pointers, stream, *, reject=False, attrs=None):
        attr = attrs or (1.e-6, self.mode, self.rotary)
        error = self.call(ct.byref(self.handle), pointers, self.shape,
                          self.device, stream, *attr)
        if reject and not error:
            raise AssertionError("accepted invalid call")
        if not reject and error:
            raise RuntimeError(error.decode())

    def close(self):
        self.lib.qk_release(self.handle)
        self.handle = ct.c_void_p()


class Case:
    def __init__(self, device, shape, mode, mask, offset, seed, special=False, exact=False):
        t, hq, hk, d, width, qp, gp = shape
        gen = torch.Generator().manual_seed(seed)

        def bf(*dims):
            return (torch.randn(*dims, generator=gen) * .5).bfloat16()

        gq, gk = bf(t, hq, gp), bf(t, hk, d)
        q, k = bf(t, hq, qp), bf(t, hk, d)
        wq, wk = bf(d), bf(d)
        c, s = bf(t, width), bf(t, width)
        rq, rk = (torch.rand(t, h, generator=gen) + .375 for h in (hq, hk))
        self.exact = exact
        if exact:
            # Zero u isolates dy, so even a single skipped BF16 rounding
            # is observable. Both paths read the same weight allocation.
            q.zero_()
            k.zero_()
            rq.fill_(1)
            rk.fill_(1)
            wq.fill_(1 - mode)
            wk.fill_(1 - mode)
        if special:
            gq[0, 0, :4] = torch.tensor([float('inf'), -float('inf'), float('nan'), -0.])
            gk[-1, -1, -1] = float('nan')
        self.expected = {}
        for i, (g, x, w, r) in enumerate(((gq, q, wq, rq), (gk, k, wk, rk))):
            dx, dw = reference(g[..., :d], x[..., :d], w, c, s, r, mode)
            self.expected[10 + i] = dx
            if mask & (1 << i):
                self.expected[12 + i] = dw

        self.start = 16 + offset
        self.host, self.buffers = [], []
        inputs = [gq, gk, q, k, wq, wk, c, s, rq, rk]
        for i, x in enumerate(inputs + [gq[..., :d], gk, wq, wk]):
            buf = torch.full((self.start + x.numel() + 19,), -77, dtype=x.dtype)
            if i < 10:
                buf[self.start:-19].copy_(x.flatten())
            self.host.append(buf)
            self.buffers.append(buf.to(device, copy=True))
        self.ptr = (ct.c_void_p * 14)(*[v[self.start:].data_ptr()
                                      if i < 10 or i in self.expected else None
                                      for i, v in enumerate(self.buffers)])

        if exact:
            self.ptr[5] = self.ptr[4]

    def check(self):
        result = []
        for i, (v, original) in enumerate(zip(self.buffers, self.host)):
            got = v.to("cpu", copy=True)
            if i in self.expected:
                expected = self.expected[i]
                out = got[self.start:-19].view_as(expected)
                if self.exact:
                    torch.testing.assert_close(out, expected, atol=0, rtol=0)
                else:
                    torch.testing.assert_close(out, expected, atol=.008, rtol=.016, equal_nan=True)
                result.append(out.clone())
                out.fill_(-77)
            if not torch.equal(got.view(torch.uint8), original.view(torch.uint8)):
                raise AssertionError(f"storage changed outside output {i}")
        return result


def check(path, device, shape, mode, mask, *, special=False, rotary=None, exact=False):
    plan = Plan(path, device, shape, mode, shape[4] if rotary is None else rotary)
    a, b = [Case(device, shape, mode, mask, i, 4147 + i, special, exact) for i in range(2)]
    streams = [torch.npu.Stream(device=device) for _ in range(2)]
    torch.npu.synchronize()
    sa, sb = [v.npu_stream for v in streams]
    try:
        for attrs in ((0., mode, shape[4]), (float('nan'), mode, shape[4]),
                      (1.e-6, 2, shape[4]), (1.e-6, mode, shape[3] + 2)):
            plan.invoke(a.ptr, sa, reject=True, attrs=attrs)
        plan.invoke(a.ptr, sa)  # prepare
        plan.invoke(a.ptr, sa)  # execute
        streams[0].synchronize()
        a.check()
        for i, j, shift in ((10, 0, 0), (10, 2, 2), (11, 10, 0),
                            (11, 10, 2), (10, 10, 1), (8, 8, 2), (12, 4, 0), (13, 12, 2)):
            if b.ptr[i] and b.ptr[j]:
                bad = type(b.ptr)(*b.ptr)
                bad[i] = b.ptr[j] + shift
                plan.invoke(bad, sb, reject=True)
        bad = type(b.ptr)(*b.ptr)
        bad[12] = None if b.ptr[12] else b.buffers[12][b.start:].data_ptr()
        plan.invoke(bad, sb, reject=True)
        streams[1].synchronize()
        for v, original in zip(b.buffers, b.host):
            assert torch.equal(v.cpu().view(torch.uint8), original.view(torch.uint8))
        plan.invoke(b.ptr, sb)
        streams[1].synchronize()
        b.check()
        a.check()
        plan.invoke(a.ptr, sa)
        streams[0].synchronize()
        a.check()
        b.check()
        print('PASS', shape, mode, mask, special, rotary, exact)
    finally:
        plan.close()


def suite(lib, dev):
    for m in (0, 1):
        for bits in range(4):
            check(lib, dev, (7, 24, 4, 256, 64, 512, 256), m, bits)
        check(lib, dev, (3, 24, 4, 256, 64, 512, 256), m, 3, exact=True)
        check(lib, dev, (5, 24, 4, 256, 64, 256, 512), m, 3)
        check(lib, dev, (3, 2, 1, 128, 128, 128, 128), m, 3, rotary=0)
        check(lib, dev, (2, 24, 4, 256, 64, 512, 256), m, 3, special=True)
    check(lib, dev, (139, 24, 4, 256, 64, 512, 256), 1, 3)


if __name__ == '__main__':
    import torch_npu

    library, index = sys.argv[1:]
    device = torch.device('npu', int(index))
    torch.npu.set_device(device)
    suite(library, device)
