"""Run against two independently linked next consumers on the same Hygon card."""
import ctypes as c
import json
import statistics
import sys

import torch

ptr = c.c_void_p
array = ptr * 5


def load(name):
    fn = c.CDLL('./' + name + '-check.so').replace_call
    fn.restype = c.c_char_p
    fn.argtypes = [c.c_int] * 6 + [c.c_float, ptr, ptr, ptr, ptr, ptr]
    return fn


def bits(x):
    return x.view(torch.int16)


def equal(x, y):
    return torch.equal(bits(x.cpu()), bits(y.cpu()))


def run(name, t, m, v=512, h=4096, mode='both', offset=0, gap=0, special=False):
    torch.manual_seed(921)
    pad, scale = 0, -1.125
    if 'nopad' in name:
        pad, scale = -1, 1.
    if 'zero_scale' in name:
        scale = -0.
    pos = torch.arange(t - m, t, dtype=torch.int32)
    if 'tail' in name:
        pos = torch.arange(m, dtype=torch.int32) * t // m
        pos[-1] = t - 1
    elif m < t:
        pos -= (t - m) // 2
    ids = torch.arange(t) % (17 if 'rep' in name else v)
    if 'one' in name:
        ids.fill_(1)
    ids[pos.long()] = 2**55 + 7  # Invalid as a text ID.
    dy = torch.randint(-32, 33, (t, h)).bfloat16() / 16
    if special:
        raw = torch.tensor([0, -32768, 1, 0x7f80, -128, 0x7fc3, -1, 0x7f7f], dtype=torch.int16)
        bits(dy)[:, :8] = raw
        dy[:3, 8] = torch.tensor([2.**40, 1., -2.**40])
    ref = torch.zeros(v, h)
    if mode != 'updates':
        touched = torch.zeros(v, dtype=torch.bool)
        cpu_grad = dy.float()
        if t > 2048 or gap:
            # gfx936 ATen FP32 atomic accumulation flushes subnormal inputs.
            cpu_grad[cpu_grad.abs() < torch.finfo(torch.float32).tiny] = 0.
        for i, key in enumerate(ids.tolist()):
            if key != pad and key < v:
                ref[key].add_(cpu_grad[i])
                touched[key] = True
        ref = (ref * scale).bfloat16()
        ref[~touched] = 0  # Pure memset for absent IDs, even for negative scale.
        if t > 2048 or gap:
            ref.add_(0.)  # Final BF16 index_add into a zero table.
        bits(ref)[ref.isnan()] = 0x7fc0
    expect = dy.index_select(0, pos.long())

    def buffers(off):
        def alloc(n):
            return torch.full((n * (h + gap) + off + 8,), -9., dtype=torch.bfloat16, device='cuda')
        storage = [alloc(t), ids.cuda(), pos.cuda(), alloc(v) if mode != 'updates' else None,
                   alloc(m) if mode != 'table' else None]
        def view(x, n):
            return x[off:-8].view(n, h + gap)[:, :h] if x is not None else None
        targets = [view(storage[0], t), storage[1], storage[2], view(storage[3], v), view(storage[4], m)]
        targets[0].copy_(dy)
        torch.cuda.synchronize()
        return storage, targets, array(*(x.data_ptr() if x is not None else None for x in targets))

    data, targets, addresses = buffers(offset)
    before = [x.cpu() if x is not None else None for x in data]
    s0, s1 = streams
    params = (t, h, v, m, h + gap, pad, scale, s0.cuda_stream, s1.cuda_stream)

    def call(fn, src=addresses, dst=None, reject=False):
        us = c.c_double()
        msg = fn(*params, src, dst, c.byref(us))
        if reject:
            assert msg and b'overlap' in msg, msg
        elif msg:
            raise RuntimeError(msg.decode())
        assert torch.cuda.current_stream() == original
        return us.value

    def check():
        for i, (buf, saved) in enumerate(zip(data, before)):
            if buf is None:
                continue
            if i >= 3:
                goal = ref if i == 3 else expect
                saved[offset:-8].view(-1, h + gap)[:, :h].copy_(goal)
            if not equal(buf, saved):
                bad = (bits(buf.cpu()) != bits(saved)).nonzero().flatten()
                raise AssertionError((name, i, len(bad), bad[:5], bits(buf.cpu())[bad[:5]], bits(saved)[bad[:5]]))

    for index, fn in enumerate(functions):
        print('CHECK', name, index, flush=True)
        for x in targets[3:]:
            if x is not None:
                x.fill_(-9)
        torch.cuda.synchronize()
        call(fn)
        check()
        if trace:
            continue
        other, views, old = buffers(1 if not offset else 0)
        views[0].zero_()
        views[1].fill_(1)
        views[2].copy_(torch.arange(m, device='cuda', dtype=torch.int32))
        for x in targets[3:]:
            if x is not None:
                x.fill_(-9)
        torch.cuda.synchronize()
        call(fn, old, addresses)
        check()
        for x in views[3:]:
            if x is not None:
                assert x.eq(-9).all()
        if mode == 'both':
            for i, j in [(3, 0), (4, 0), (4, 3), (3, 1), (4, 2)]:
                fake = array(*addresses)
                fake[i] = fake[j]
                call(fn, fake, reject=True)
                call(fn, old, fake, reject=True)
            check()
    print('PASS', name, t, h, m, v, mode, offset, gap, flush=True)
    if trace or special:
        return
    samples = [[], []]
    for i in range(8 + pairs):
        for k in (i % 2, 1 - i % 2):
            dt = call(functions[k])
            if i >= 8:
                samples[k].append(dt)
    check()
    print('DATA', name, json.dumps(samples), flush=True)
    print('MEDIAN', name, *map(statistics.median, samples), flush=True)


if __name__ == '__main__':
    assert torch.cuda.device_count() == 1
    torch.cuda.set_device(0)
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    streams = [torch.cuda.Stream() for _ in range(2)]
    original = torch.cuda.current_stream()
    functions = [load('prev'), load('infiniops')]
    trace = sys.argv[1] == 'trace'
    pairs = 0 if trace else int(sys.argv[1])
    run('dense', 512, 384)
    run('rep_tail', 511, 73)
    run('frozen', 4096, 3072, mode='updates')
    run('short_updates', 256, 192, mode='updates')
    run('offset', 512, 32, offset=1)
    run('rep_tail_long', 4096, 513, v=4096)
    run('near_all', 512, 511)
    run('boundary', 513, 81, v=1024)
    if not trace:
        run('long_special', 2049, 127, v=2050, special=True)
        run('rep_special', 512, 211, special=True)
        run('one', 512, 1)
        run('rep_table', 256, 47, mode='table')
        run('small', 32, 8, v=64)
        run('all', 512, 512)
        run('dense_limit', 512, 448)
        run('near_all_tail', 512, 477)
        run('tiny_updates', 7, 2, mode='updates')
        run('tiny', 7, 2, v=5)
        run('short_sparse', 128, 1, mode='updates')
        run('long_dense', 4096, 3072, v=4096)
        run('long_table', 4096, 256, v=4096, mode='table')
        run('long_one', 4096, 1, v=512)
        run('long_offset', 2049, 191, offset=1)
        run('long_tail_updates', 4096, 51, mode='updates')
        run('width_tail', 257, 13, h=4097)
        run('stride', 256, 29, gap=3)
        run('all_table', 512, 512, mode='table')
        run('zero_scale', 129, 19)
        run('nopad_rep', 255, 3)
        run('nopad_rep_long', 2049, 91)
        run('rep_special_one', 511, 32, special=True)
        run('large_vocab', 512, 256, v=32768)
