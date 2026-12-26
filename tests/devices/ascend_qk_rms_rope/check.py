"""External consumer of the installed typed SDK. Use one visible 910B2C."""
import ctypes as ct
import json
import os
import sys
import torch


def library(path):
    lib = ct.CDLL(path)
    void = ct.c_void_p
    size = ct.c_size_t
    lib.qkr.argtypes = [ct.POINTER(void), ct.POINTER(void), ct.POINTER(size), void,
                        ct.c_float, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.POINTER(size)]
    lib.qkr.restype = ct.c_char_p
    lib.release_qkr.argtypes = [void]
    lib.release_qkr.restype = None
    return lib


def fixture(shape, seed, mask=3):
    t, hq, hk, d, r, qp, kp = shape
    rng = torch.Generator().manual_seed(seed)

    def bf(*size):
        return torch.randn(*size, generator=rng).bfloat16()

    q, k = bf(t, hq, qp), bf(t, hk, kp)
    wq, wk = bf(d), bf(d)
    ids = torch.randint(0, t + 3, (t,), generator=rng)
    if t >= 3:
        ids[:3] = torch.tensor([t, 0, t])
    phase = torch.arange(t + 3)[:, None] * torch.rand(r, generator=rng)
    c, s = phase.cos()[ids].bfloat16(), phase.sin()[ids].bfloat16()
    gq, gk = bf(t, hq, d), bf(t, hk, d)
    return [q, k, wq, wk, c, s, torch.empty_like(gq), torch.empty_like(gk), torch.empty(t, hq),
            torch.empty(t, hk), gq, gk, torch.empty_like(gq), torch.empty_like(gk),
            torch.empty_like(wq) if mask & 1 else None, torch.empty_like(wk) if mask & 2 else None]


class Case:
    def __init__(self, shape, mode, host, shift=0):
        self.shape = (ct.c_size_t * 7)(*shape)
        self.attrs = (1e-6, mode, 0 if shape[4] == shape[3] else shape[4])
        self.host = host
        self.mem, self.data = [], []
        for i, x in enumerate(host):
            if x is None:
                self.data.append(None)
                continue
            buf = torch.full((x.numel() + 64,), -77, device='npu:0', dtype=x.dtype)
            self.mem.append((buf, shift + 16, x.numel()))
            view = buf[shift + 16:shift + 16 + x.numel()].view_as(x)
            if i in (0, 1, 2, 3, 4, 5, 10, 11):
                view.copy_(x)
            self.data.append(view)
        self.data.append(torch.empty(48 * 256 * 4, dtype=torch.uint8, device='npu:0'))
        self.ptr = (ct.c_void_p * 17)(*[x.data_ptr() if x is not None else 0 for x in self.data])
        torch.npu.synchronize()

    def verify_storage(self):
        for buf, start, n in self.mem:
            cpu = buf.cpu()
            assert (cpu[:start] == -77).all() and (cpu[start + n:] == -77).all()
        for j in (0, 1, 2, 3, 4, 5, 10, 11):
            assert torch.equal(self.host[j].view(torch.uint8), self.data[j].cpu().view(torch.uint8))


class Pair:
    def __init__(self, lib, case, stream, pinned):
        self.lib = lib
        self.handle = ct.c_void_p()
        self.stream = stream.npu_stream
        self.bytes = ct.c_size_t()
        self.pinned = pinned
        self.invoke(case, 0)
        assert self.bytes.value <= case.data[16].numel()

    def invoke(self, case, op, reject=False, stream=None):
        err = self.lib.qkr(ct.byref(self.handle), case.ptr, case.shape,
                           self.stream if stream is None else stream, *case.attrs,
                           self.pinned, op, ct.byref(self.bytes))
        if reject:
            assert err, "invalid execution accepted"
        elif err:
            raise RuntimeError(err.decode())

    def close(self):
        self.lib.release_qkr(self.handle)


def reference(host, j, mode, eps, supplied=None, fp64=False):
    """Explicit product, affine and rotation roundings, independent row reductions."""
    def cast(x):
        return x.double() if fp64 else x.float()

    g = cast(host[j + 10])
    x, w = cast(host[j][..., :g.shape[-1]]), cast(host[j + 2])
    c, s = (cast(v)[:, None] for v in host[4:6])
    r = c.size(-1)
    stat = (x.square().mean(-1) + eps).rsqrt() if supplied is None else cast(supplied)
    u = x * stat.unsqueeze(-1)
    norm = u if mode else cast(u.bfloat16())
    gamma = w + mode
    a = (norm * gamma).bfloat16()

    def turn(t):
        left, right = t.chunk(2, -1)
        return torch.cat([-right, left], -1)

    def mul(v, t):
        return cast((v[..., :r] * t).bfloat16())

    y = a.clone()
    y[..., :r] = (mul(cast(a), c) + mul(turn(cast(a[..., :r])), s)).bfloat16()
    dy = g.clone()
    dy[..., :r] = cast((mul(g, c) - turn(mul(g, s))).bfloat16())
    p = dy * gamma
    if not mode:
        p = cast(p.bfloat16())
    dx = (stat.unsqueeze(-1) * (p - u * (p * u).mean(-1, keepdim=True))).bfloat16()
    dw = (dy * norm).sum((0, 1)).bfloat16()
    return {6 + j: y, 8 + j: stat, 12 + j: dx, 14 + j: dw}


def delta(a, b, atol):
    bad = (a != b) & ~(a.isnan() & b.isnan())
    diff = (a.double() - b.double()).abs()
    return [int(bad.sum()), int((bad & ~(diff <= atol)).sum()), float(diff[bad].max()) if bad.any() else 0.]


def check(case, plan, stream):
    for i in (6, 7, 8, 9, 12, 13, 14, 15):
        if case.data[i] is not None:
            case.data[i].fill_(-77)
    torch.npu.synchronize()
    plan.invoke(case, 1)
    stream.synchronize()
    plan.invoke(case, 2)
    stream.synchronize()
    case.verify_storage()
    eps, mode, _ = case.attrs
    got = {i: case.data[i].cpu() for i in (6, 7, 8, 9, 12, 13, 14, 15) if case.data[i] is not None}
    report = {}
    for j in (0, 1):
        ref = reference(case.host, j, mode, eps)
        saved = reference(case.host, j, mode, eps, got[j + 8])
        for i in ref:
            if i in got:
                report[i] = delta(got[i], (ref if i < 10 else saved)[i], 1.e-5 if i in (8, 9) else .004)
        report[20 + j] = delta(got[j + 6], saved[j + 6], 0)
    print('CHECK', list(case.shape), mode, int(plan.pinned), json.dumps(report), flush=True)
    return got, report


def main():
    import torch_npu
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    lib = library(sys.argv[1])
    stream = torch.npu.Stream(device=0)
    print('PID', os.getpid(), torch.__version__, torch_npu.__version__)
    for shape, mode in [((7, 3, 2, 128, 64, 256, 128), 0),
                        ((139, 24, 4, 256, 64, 512, 256), 1),
                        ((316, 8, 4, 256, 256, 256, 256), 1)]:
        case = Case(shape, mode, fixture(shape, 4147))
        for pinned in (False, True):
            plan = Pair(lib, case, stream, pinned)
            try:
                _, report = check(case, plan, stream)
                if pinned:
                    assert all(not v[1] for v in report.values())
            finally:
                plan.close()


if __name__ == '__main__':
    main()
