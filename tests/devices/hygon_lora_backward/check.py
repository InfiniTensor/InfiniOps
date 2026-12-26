"""Run with python check.py path/to/libhygon_lora_backward.so on one idle Hygon GPU."""
import ctypes as ct
import sys

import torch


def case(rows, rank, shift, with_dx):
    f, h = 12288, 4096
    sizes = [(rows, h), (rows, f), (h, f), (rank, f), (h, rank),
             (rows, rank), (rows, f), (rank, f), (h, rank)]
    buffers, tensors = [], []
    for i, (m, n) in enumerate(sizes):
        raw = torch.full((m*n + 32,), 17, dtype=torch.bfloat16, device="cuda")
        buffers.append(raw)
        view = raw[8+shift:8+shift+m*n].view(m, n)
        if i < 6:
            view.zero_()
        tensors.append(view)
    dy, x, w, a, b, z = tensors[:6]
    value = 1 if shift == 0 else -1
    dy[:, -1] = value
    b[-1, 0] = b[-1, -1] = 1
    x[-1, -1] = 3
    z[-1, -1] = 5
    # dZ @ A gives 2 + 1/128 at column zero before BF16 rounding.
    # Adding -2 before rounding would incorrectly leave a nonzero residual.
    a[0, 0], a[-1, 0], a[-1, -1] = 1, 1/256, 2
    w[-1, 0], w[-1, -1] = -2, -1
    expected = [v.clone() for v in buffers]
    dx, da, db = [v[8+shift:8+shift+m*n].view(m, n)
                  for v, (m, n) in zip(expected[6:], sizes[6:])]
    if with_dx:
        dx.zero_()
        dx[:, -1] = 3 * value
    da.zero_()
    da[0, -1] = da[-1, -1] = 6 * value
    db.zero_()
    db[-1, -1] = 10 * value
    return tensors, buffers, expected


def main():
    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise RuntimeError("Restrict visibility to one Hygon device")
    torch.cuda.set_device(0)
    streams = [torch.cuda.Stream() for _ in range(2)]
    ptr = ct.c_void_p
    run = ct.CDLL(sys.argv[1]).check_backward
    run.argtypes = [ct.c_int] * 3 + [ct.POINTER(ptr)] * 2
    for rows in (315, 330, 357):
        for rank in (8, 16):
            for with_dx in (True, False):
                pair = [case(rows, rank, offset, with_dx) for offset in (0, 1)]
                torch.cuda.synchronize()
                buffers = (ptr * 18)(*(v.data_ptr() for tensors, _, _ in pair for v in tensors))
                handles = (ptr * 2)(*(s.cuda_stream for s in streams))
                rc = run(rows, rank, with_dx, buffers, handles)
                if rc:
                    raise RuntimeError(f"driver returned {rc}")
                for offset, (_, actual, expected) in enumerate(pair):
                    for i, (got, want) in enumerate(zip(actual, expected)):
                        if not torch.equal(got, want):
                            raise AssertionError((rows, rank, with_dx, offset, i))
                del pair


if __name__ == "__main__":
    main()
