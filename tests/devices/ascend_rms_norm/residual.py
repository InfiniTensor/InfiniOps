"""Run residual.py /path/to/libascend_residual_rms.so DEVICE with torch_npu."""

import ctypes as ct
import sys

import torch
import torch_npu  # noqa: F401


class Plans:
    def __init__(self, lib, tensors, mode, stream, eps=1.e-6):
        self.lib = lib
        self.handle = ct.c_void_p()
        self.mode = mode
        self.eps = eps
        self.stream = stream
        self.bytes = ct.c_size_t()
        self.scratch = None
        lib.residual_check.restype = ct.c_char_p
        lib.residual_check.argtypes = [
            ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p), ct.c_int, ct.c_void_p,
            ct.c_size_t, ct.c_size_t, ct.c_float, ct.c_int, ct.c_void_p,
            ct.POINTER(ct.c_size_t), ct.c_int,
        ]
        lib.residual_release.argtypes = [ct.c_void_p]
        lib.residual_release.restype = None
        self.run(tensors, 0)
        if self.bytes.value:
            self.scratch = torch.empty(self.bytes.value, dtype=torch.uint8, device=tensors[0].device)

    def run(self, tensors, phase=3, *, stream=None, reject=False, mode=None, args=None):
        if args is None:
            args = pointers(tensors)
        workspace = None if self.scratch is None else self.scratch.data_ptr()
        msg = self.lib.residual_check(
            ct.byref(self.handle), args, tensors[0].device.index,
            (self.stream if stream is None else stream).npu_stream,
            *tensors[0].shape, self.eps, self.mode if mode is None else mode,
            workspace, ct.byref(self.bytes), phase)
        if msg and not reject:
            raise RuntimeError(msg.decode())
        if not msg and reject:
            raise AssertionError("expected rejection")

    def close(self):
        self.lib.residual_release(self.handle)
        self.handle = ct.c_void_p()


def pointers(tensors):
    return (ct.c_void_p * 11)(*[v.data_ptr() if v is not None else None for v in tensors])


def data(device, rows, cols, mode, mask=3, guard=16, exceptional=False, seed=0):
    g = torch.Generator().manual_seed(92317 + rows + cols + seed)

    def rand(*shape):
        return torch.randn(*shape, generator=g).bfloat16()

    x, skip, dy, ds = (rand(rows, cols) for _ in range(4))
    w = (rand(cols).float() * .25 + (0 if mode else 1)).bfloat16()
    # Both even and odd half-ULP ties. Include a completely zero row.
    x[0] = 1
    x[0, 1::2] = 1 + 2**-7
    skip[0] = 2**-8
    if rows > 1:
        skip[1] = -x[1]
    if exceptional:
        x[2, 3] = float("nan")
        skip[3, 7] = float("inf")
        x[4, 1] = -float("inf")
        dy[5, 9] = float("inf")
        ds[6, 15] = float("nan")
    host = [x, skip, w, None, None, None, dy, ds if mask & 1 else None, None, None, None]
    live, buffers = [], []
    for i, source in enumerate(host):
        if (i == 7 and not mask & 1) or (i == 10 and not mask & 2):
            live.append(None)
            continue
        size = rows if i == 5 else cols if i in (2, 10) else rows * cols
        dtype = torch.float32 if i == 5 else torch.bfloat16
        buf = torch.full((size + 2 * guard,), -77, dtype=dtype, device=device)
        buffers.append(buf)
        value = buf[guard:-guard]
        if i not in (2, 5, 10):
            value = value.view(rows, cols)
        if source is not None:
            value.copy_(source)
        live.append(value)
    torch.npu.synchronize(device)
    return live, host, buffers


def equal(a, b):
    torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)


def verify(live, host, buffers, mode, guard, eps, *, fixed_tree=True):
    x, skip, w, _, _, _, dy, ds, *_ = host
    actual = [v.cpu() if v is not None else None for v in live]
    for i, v in enumerate(host):
        if v is not None:
            equal(actual[i], v)
    for buf in buffers:
        raw = buf.cpu()
        assert (raw[:guard] == -77).all() and (raw[-guard:] == -77).all()
    total = (x.float() + skip.float()).bfloat16()
    equal(actual[3], total)
    r = actual[5]
    expected = (total.double().square().mean(1) + eps).rsqrt().float()
    torch.testing.assert_close(r, expected, rtol=2.e-6, atol=1.e-6, equal_nan=True)
    u = total.float() * r[:, None]
    affine = u if mode else u.bfloat16().float()
    gamma = 1 + w.float() if mode else w.float()
    equal(actual[4], (affine * gamma).bfloat16())
    p = dy.float() * gamma
    if not mode:
        p = p.bfloat16().float()
    proj = (p * u).double().mean(1, keepdim=True)
    dx = ((p.double() - u.double() * proj) * r[:, None]).bfloat16()
    if ds is not None:
        dx = (dx.float() + ds.float()).bfloat16()
    torch.testing.assert_close(actual[8], dx, rtol=.016, atol=.008, equal_nan=True)
    equal(actual[9], actual[8])
    if live[10] is not None:
        prod = dy.float() * affine
        ref = prod.double().sum(0).bfloat16()
        torch.testing.assert_close(actual[10], ref, rtol=.016, atol=.008, equal_nan=True)
        if fixed_tree:
            rows, cols = total.shape
            parts = min(32, 1 << (rows.bit_length() - 1))
            partial = torch.zeros(parts, cols)
            for part in range(parts):
                for i in range(rows * part // parts, rows * (part + 1) // parts):
                    partial[part].add_(prod[i])
            while parts > 1:
                parts //= 2
                partial[:parts].add_(partial[parts:parts * 2])
            equal(actual[10], partial[0].bfloat16())


def check(lib, device, stream, other, rows, cols, mode, mask, exceptional=False):
    original, host, buffers = data(device, rows, cols, mode, mask, exceptional=exceptional)
    plans = Plans(lib, original, mode, stream)
    torch.npu.synchronize(device)
    assert bool(plans.bytes.value) == bool(mask & 2)
    for phase in (1, 2):
        plans.run(original, phase, stream=other, reject=True)
        plans.run(original, phase, mode=1 - mode, reject=True)
        for index in ([0, 1, 2, 3, 4, 5] if phase == 1 else [2, 3, 5, 6, 7, 8, 9, 10]):
            args = pointers(original)
            args[index] = None if args[index] else args[0]
            plans.run(original, phase, args=args, reject=True)
        args = pointers(original)
        args[4 if phase == 1 else 9] = args[3 if phase == 1 else 8] + 2
        plans.run(original, phase, args=args, reject=True)
    if mask & 2:
        saved = plans.scratch
        plans.scratch = None
        plans.run(original, 2, reject=True)
        plans.scratch = torch.empty(saved.numel() + 1, dtype=torch.uint8, device=device)[1:]
        plans.run(original, 2, reject=True)
        plans.scratch = original[6]
        plans.run(original, 2, reject=True)
        plans.scratch = saved
        plans.bytes.value -= 1
        plans.run(original, 2, reject=True)
        plans.bytes.value += 1

    for guard in (16, 17):
        if guard == 16:
            live = original
        else:
            live, host, buffers = data(device, rows, cols, mode, mask, guard, exceptional, seed=1)
        plans.run(live)
        stream.synchronize()
        verify(live, host, buffers, mode, guard, plans.eps)
        if mask & 1:
            # Recompute without dsum. The add must use the rounded gradient.
            separate = list(live)
            separate[7] = None
            separate[8:10] = [torch.empty_like(live[8]) for _ in range(2)]
            base = Plans(lib, separate, mode, stream)
            torch.npu.synchronize(device)
            base.run(separate, 2)
            stream.synchronize()
            equal(live[8].cpu(), (separate[8].cpu().float() + host[7].float()).bfloat16())
            base.close()
    plans.close()
    print("PASS", rows, cols, mode, mask, exceptional, plans.bytes.value)


def concurrent(lib, device, streams):
    # Preparation uses the caller's stream. Order it before either launch,
    # and keep both the plan and its workspace private to each stream.
    cases = []
    for mode, stream in enumerate(streams):
        live, host, buffers = data(device, 317, 2560, mode, seed=mode)
        plan = Plans(lib, live, mode, stream)
        cases.append((plan, live, host, buffers))
    torch.npu.synchronize(device)
    for _ in range(3):
        for plan, live, _, _ in cases:
            plan.run(live)
    for stream in streams:
        stream.synchronize()
    for plan, live, host, buffers in cases:
        verify(live, host, buffers, plan.mode, 16, plan.eps)
        plan.close()
    print("PASS two independent streams")


def boundaries(lib, device, stream):
    # Uniform rows give exact FP32 square sums here. For 3584 columns
    # multiplying by a rounded reciprocal would change the BF16 result.
    for x, w, dy, eps, mode, index, expected in [
            (0.1533203125, 0.004119873046875, 1., 1.e-5, 1, 4, 1.0078125),
            (0.99609375, 1., 0.99609375, 0.0077972412109375, 0, 8, 0.007781982421875)]:
        live, _, _ = data(device, 1, 3584, mode, mask=0)
        for i, value in ((0, x), (1, 0.), (2, w), (6, dy)):
            live[i].fill_(value)
        plans = Plans(lib, live, mode, stream, eps)
        torch.npu.synchronize(device)
        plans.run(live)
        stream.synchronize()
        got = live[index].cpu()
        equal(got, torch.full_like(got, expected))
        plans.close()
    print("PASS non-power-of-two division")


def main():
    lib = ct.CDLL(sys.argv[1])
    device = torch.device("npu", int(sys.argv[2]))
    torch.npu.set_device(device)
    stream, other = (torch.npu.Stream(device=device) for _ in range(2))
    boundaries(lib, device, stream)
    concurrent(lib, device, (stream, other))
    for mode in (0, 1):
        for rows, cols, mask in [(1, 128, 3), (9, 1152, 0), (31, 2048, 1),
                                 (33, 3584, 2), (316, 2560, 3), (317, 1408, 3), (683, 4096, 3),
                                 (1024, 5120, 3)]:
            check(lib, device, stream, other, rows, cols, mode, mask)
        check(lib, device, stream, other, 9, 1024, mode, 3, True)
    for rows, cols in [(3, 127), (3, 129), (3, 5121), (1025, 128)]:
        live, *_ = data(device, rows, cols, 0)
        try:
            Plans(lib, live, 0, stream)
        except RuntimeError:
            continue
        raise AssertionError("unsupported size selected")


if __name__ == "__main__":
    main()
