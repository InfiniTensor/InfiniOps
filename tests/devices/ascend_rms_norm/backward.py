"""Run with an ATen Ascend SDK built with INFINIOPS_ATEN_ASCENDC_RMS_BACKWARD=ON.

python3 backward.py /path/to/libascend_rms_backward.so 0
Use an Ascend910B2C with torch_npu initialized and the default tuning policy.
"""
import ctypes as ct
import sys

import torch


def reference(dy, x, w, r, mode):
    # Preserve the two distinct BF16 rounding points in STD. Use double for
    # the reference sums so that neither device reduction order is assumed.
    u = x.float() * r[:, None]
    p = (dy.float() * (1 + w.float()) if mode
         else (dy.float() * w.float()).bfloat16().float())
    mean = (p * u).double().mean(1, keepdim=True)
    dx = (r[:, None].double() * (p.double() - u.double() * mean)).bfloat16()
    dw = (dy.float() * (u if mode else u.bfloat16().float())).double().sum(0).bfloat16()
    return dx, dw


def run(call, device, n, d, mode, need_dw, *, pad=0, guard=16, explicit=False):
    g = torch.Generator().manual_seed(20261226 + n * 10000 + d + mode)
    dy = torch.randn(n, d + pad, generator=g).bfloat16()
    x = torch.randn(n, d, generator=g).bfloat16()
    w = (torch.randn(d, generator=g) * .24 + (0 if mode else 1)).bfloat16()
    r = x.float().square().mean(1).add(1.e-6).rsqrt()
    if (n, d, mode, need_dw) == (330, 4096, 0, True):
        r = torch.linspace(.25, 1.75, n)
        w[::4] = -1
    expected = reference(dy[:, :d], x, w, r, mode)
    tensors = [v.to(device) for v in (dy, x, w, r)]
    buffers = [torch.full((size + 2 * guard,), -77, dtype=torch.bfloat16, device=device)
               for size in (n * d, d)]
    dx, dw = (z[guard:-guard] for z in buffers)
    ptr = (ct.c_void_p * 6)(*[v.data_ptr() for v in tensors], dx.data_ptr(),
                            dw.data_ptr() if need_dw else None)
    stream = torch.npu.current_stream().npu_stream if explicit else None
    first = None
    for batch in (1, 8):
        for _ in range(batch):
            error = call(ptr, device.index, stream, n, d, d + pad, mode)
            if error:
                raise RuntimeError(error.decode())
            # Pressure the stream-local temporary allocator immediately.
            if need_dw:
                torch.empty((32, d), dtype=torch.float32, device=device).fill_(37)
        actual = [v.cpu() for v in buffers]
        for z in actual:
            if not ((z[:guard] == -77).all() and (z[-guard:] == -77).all()):
                raise AssertionError("RMSNorm backward overwrite")
        if not need_dw and not (actual[1] == -77).all():
            raise AssertionError("unexpected dw write")
        for i in range(1 + int(need_dw)):
            got = actual[i][guard:-guard].view_as(expected[i])
            torch.testing.assert_close(got, expected[i], atol=.008, rtol=.016)
            if first is not None and not pad and n >= 128:
                torch.testing.assert_close(actual[i], first[i], atol=0, rtol=0)
        first = actual
    print("PASS", n, d, mode, need_dw, pad, guard, explicit)


def check_tree(call, device):
    # At 128 rows each part owns four rows. Parts 0 and 16 must cancel
    # before adding part 1. A sequential FP32 sum would lose the unit.
    n, d = 128, 1024
    dy = torch.zeros(n, d, dtype=torch.bfloat16)
    dy[0], dy[4], dy[64] = 2**24, 1, -(2**24)
    inputs = [dy.to(device), torch.ones_like(dy, device=device),
              torch.ones(d, dtype=torch.bfloat16, device=device),
              torch.ones(n, dtype=torch.float32, device=device)]
    dx = torch.empty_like(inputs[1])
    dw = torch.empty_like(inputs[2])
    ptr = (ct.c_void_p * 6)(*[v.data_ptr() for v in inputs], dx.data_ptr(), dw.data_ptr())
    error = call(ptr, device.index, None, n, d, d, 0)
    if error:
        raise RuntimeError(error.decode())
    torch.testing.assert_close(dw.cpu(), torch.ones(d, dtype=torch.bfloat16), atol=0, rtol=0)
    torch.testing.assert_close(dx.cpu(), torch.zeros_like(dy), atol=0, rtol=0)
    print("PASS fixed dw reduction tree")


if __name__ == "__main__":
    import torch_npu  # noqa: F401

    torch.npu.set_device(int(sys.argv[2]))
    device = torch.device("npu", int(sys.argv[2]))
    if "910B2C" not in torch.npu.get_device_name(device.index):
        raise RuntimeError("requires Ascend910B2C")
    call = ct.CDLL(sys.argv[1]).check_ascend_rms_backward
    call.argtypes = [ct.POINTER(ct.c_void_p), ct.c_int, ct.c_void_p, ct.c_size_t,
                     ct.c_size_t, ct.c_ssize_t, ct.c_int]
    call.restype = ct.c_char_p
    check_tree(call, device)
    for mode in (0, 1):
        for need_dw in (False, True):
            run(call, device, 330, 4096, mode, need_dw)
    run(call, device, 128, 1024, 0, True)
    run(call, device, 1024, 5120, 1, True)
    run(call, device, 316, 2048, 0, True, pad=16)
    run(call, device, 2, 4, 1, True)
    with torch.npu.stream(torch.npu.Stream()):
        run(call, device, 330, 4096, 0, True, guard=65536, explicit=True)
