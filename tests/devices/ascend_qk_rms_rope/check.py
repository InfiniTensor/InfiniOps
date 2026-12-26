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


def negative(lib, stream):
    shape = (11, 3, 2, 128, 64, 256, 128)
    case = Case(shape, 1, fixture(shape, 316))
    pair = Pair(lib, case, stream, True)
    other = torch.npu.Stream(device=0)
    try:
        for op in (1, 2):
            pair.invoke(case, op, reject=True, stream=0)
            pair.invoke(case, op, reject=True, stream=other.npu_stream)
            for i in (range(10) if op == 1 else (0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13)):
                old = case.ptr[i]
                case.ptr[i] = None
                pair.invoke(case, op, reject=True)
                case.ptr[i] = old
        for dst, src, shift, op in [(6, 0, 0, 1), (7, 6, 2, 1), (9, 8, 0, 1),
                                    (12, 0, 0, 2), (14, 15, 0, 2), (16, 12, 0, 2), (16, 16, 2, 2)]:
            old = case.ptr[dst]
            case.ptr[dst] = case.ptr[src] + shift
            pair.invoke(case, op, reject=True)
            case.ptr[dst] = old
        pair.bytes.value -= 1
        pair.invoke(case, 2, reject=True)
        pair.bytes.value += 1
        for i, v in ((0, 0), (1, 25), (4, 32), (5, 129)):
            old = case.shape[i]
            case.shape[i] = v
            pair.invoke(case, 1, reject=True)
            pair.invoke(case, 2, reject=True)
            pair.invoke(case, 3, reject=True)
            case.shape[i] = old
        attrs = case.attrs
        for case.attrs in ((0., 1, 64), (float("nan"), 1, 64), (float("inf"), 1, 64),
                           (1.e-6, 2, 64), (1.e-6, 1, 63)):
            pair.invoke(case, 3, reject=True)
        case.attrs = attrs
        torch.npu.synchronize()
        for i in (6, 7, 8, 9, 12, 13, 14, 15):
            assert (case.data[i].cpu() == -77).all()
        check_context(lib, pair, case)
        for c in (case, Case(shape, 1, fixture(shape, 317), shift=1)):
            _, report = check(c, pair, stream)
            assert all(not v[1] for v in report.values())
        # A valid R=32 remains available through the default implementation.
        shape = (11, 3, 2, 128, 32, 256, 128)
        short = Case(shape, 0, fixture(shape, 812))
        pair.invoke(short, 3, reject=True)
        fallback = Pair(lib, short, stream, False)
        try:
            _, report = check(short, fallback, stream)
            assert all(not v[1] for v in report.values())
        finally:
            fallback.close()
    finally:
        pair.close()
    print("PASS metadata, alias, workspace, rebind, fallback")


def check_context(lib, pair, case):
    acl = ct.CDLL("libascendcl.so")
    primary, secondary, other = ct.c_void_p(), ct.c_void_p(), ct.c_void_p()

    def call(fn, *args):
        rc = getattr(acl, fn)(*args)
        if rc:
            raise RuntimeError(f"{fn} returned {rc}")

    def probe(native, op):
        addr, size = ct.c_void_p(), ct.c_size_t()
        err = lib.qkr(ct.byref(addr), case.ptr, case.shape, native, *case.attrs, 1, op, ct.byref(size))
        if addr.value:
            lib.release_qkr(addr)
        return err is None

    a = ct.c_void_p(pair.stream)
    call("aclrtGetCurrentContext", ct.byref(primary))
    call("aclrtCreateContext", ct.byref(secondary), 0)
    try:
        assert secondary.value and secondary.value != primary.value
        call("aclrtCreateStream", ct.byref(other))
        try:
            for op in (3, 0):
                call("aclrtSetCurrentContext", primary)
                first = [probe(a, op), probe(other, op)]
                call("aclrtSetCurrentContext", secondary)
                second = [probe(other, op), probe(a, op)]
                print("STREAM", op, first, second)
                assert first == second == [True, False]
            for op in (1, 2):
                pair.invoke(case, op, reject=True)
                pair.invoke(case, op, reject=True, stream=other.value)
        finally:
            call("aclrtSetCurrentContext", secondary)
            call("aclrtDestroyStream", other)
    finally:
        call("aclrtDestroyContext", secondary)
        call("aclrtSetCurrentContext", primary)
    graph = ct.c_void_p()
    scratch = torch.empty(64, dtype=torch.uint8, device="npu:0")
    torch.npu.synchronize()
    call("aclmdlRICaptureBegin", a, 0)
    try:
        call("aclrtMemsetAsync", ct.c_void_p(scratch.data_ptr()), ct.c_size_t(64), 0, ct.c_size_t(64), a)
        assert not probe(a, 3) and not probe(a, 0)
        for op in (1, 2):
            pair.invoke(case, op, reject=True)
    finally:
        call("aclmdlRICaptureEnd", a, ct.byref(graph))
        if graph.value:
            call("aclmdlRIDestroy", graph)
    assert probe(a, 3)
    print("PASS graph capture and context")


def edges(lib, stream):
    for shape in ((7, 3, 2, 128, 64, 256, 128), (49, 8, 4, 256, 256, 256, 256),
                  (51, 1, 24, 128, 128, 256, 256), (17, 17, 7, 256, 192, 512, 512)):
        for mode in range(2):
            for mask in range(4):
                host = fixture(shape, 7344, mask)
                if mask == 3:
                    host[0][0, 0, 0] = float("nan")
                    host[1][1, 0, 0] = float("inf")
                    host[0][2].zero_()
                    host[4][-1, 0] = -float("inf")
                    host[5][-1, -1] = float("nan")
                case = Case(shape, mode, host)
                plan = Pair(lib, case, stream, True)
                try:
                    _, report = check(case, plan, stream)
                    assert all(not v[1] for v in report.values())
                finally:
                    plan.close()
    print("PASS 32 layouts, tail blocks, special values and optional gradients")


def main():
    import torch_npu
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    lib = library(sys.argv[1])
    stream = torch.npu.Stream(device=0)
    print('PID', os.getpid(), torch.__version__, torch_npu.__version__)
    negative(lib, stream)
    edges(lib, stream)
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
