"""Exercise the Hygon ATen rank-eight forward through an installed next SDK."""
import ctypes as c
import torch


def fixture(t, f, h, scale, offset, sign, special):
    # All dot products have at most two nonzero terms, exact in FP32.
    # An unrounded base, Z, rank-eight dot or scale changes the residual.
    shapes = [(t, f), (h, f), (8, f), (h, 8), (t, h), (t, 8)]
    start = 8 + offset
    host = [torch.full((m * n + start + 8,), -9., dtype=torch.bfloat16) for m, n in shapes]
    views = [buf[start:-8].view(m, n) for buf, (m, n) in zip(host, shapes)]
    x, w, a, b, y, z = views
    for value in views[:4]:
        value.zero_()
    x[:, :2] = sign
    x[1::2, :2] *= -1
    a[:2, 0] = 1.
    a[1, 1] = 1 / 256
    w[:, 0] = -scale
    w[0::4, 1] = -1 / 256
    b[:, 0] = 1.
    b[1::4, 1] = 1 / 256
    b[2::4, 0] = 1 + 1 / 128
    b[3::4, 0] = -1.
    if special:
        b[:3, 0] = torch.tensor([float('nan'), float('inf'), -float('inf')])
    gpu = [buf.cuda() for buf in host]
    addresses = (c.c_void_p * 6)(*(buf[start:].data_ptr() for buf in gpu))

    def verify(written):
        if written:
            # All X rows are equal up to sign. Use only the two live features.
            z.copy_(x[:, :2].float() @ a[:, :2].float().T)
            base = (x[:, :2].float() @ w[:, :2].float().T).bfloat16()
            dot = (z.float() @ b.float().T).bfloat16()
            y.copy_(base.float() + (dot.float() * scale).bfloat16().float())
        for i, (actual, expect) in enumerate(zip(gpu, host)):
            actual = actual.cpu()
            assert torch.equal(actual.isnan(), expect.isnan()), i
            mask = ~expect.isnan() if i == 4 and special else slice(None)
            assert torch.equal(actual.view(torch.int16)[mask], expect.view(torch.int16)[mask]), i

    return addresses, verify


def run(t, f, h, scale, offset, special=False, reject=None):
    args = (t, f, h, scale)
    first, check_first = fixture(*args, 0, 1., special)
    rebound, check_second = fixture(*args, offset, -1., special)
    if reject == 'outputs':
        rebound[5] = rebound[4] + 2
    if reject == 'input':
        rebound[4] = rebound[0]
    torch.cuda.synchronize()
    before = torch.cuda.current_stream()
    value = float('inf') if reject == 'scale' else scale
    error = invoke(t, f, h, value, streams[0].cuda_stream, streams[1].cuda_stream, first, rebound)
    torch.cuda.synchronize()
    assert torch.cuda.current_stream() == before
    if reject:
        reason = b'finite scale' if reject == 'scale' else b'overlap'
        assert error and reason in error, error
    elif error:
        raise RuntimeError(error.decode())
    check_first(reject != 'scale')
    check_second(reject is None)
    print("PASS", args, offset, special, reject)


if __name__ == '__main__':
    assert torch.cuda.device_count() == 1
    torch.cuda.set_device(0)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    invoke = c.CDLL('./check.so').check_lora
    invoke.argtypes = [c.c_int] * 3 + [c.c_float] + [c.c_void_p] * 4
    invoke.restype = c.c_char_p
    run(330, 10240, 2560, 2., 0)
    run(362, 10240, 2560, 1.5, 1)
    for t, h in [(1, 64), (15, 63), (16, 64), (17, 65), (1024, 64), (1025, 64)]:
        run(t, 128, h, 1.5, 1)
    run(33, 128, 64, -.75, 0, special=True)
    for why in ('outputs', 'input', 'scale'):
        run(17, 128, 64, 1.5, 1, reject=why)
