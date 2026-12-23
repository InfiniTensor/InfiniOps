"""Use the same low-precision inputs and independent FP64 reference for both SDKs."""

import argparse
import ctypes
import hashlib
import json
import math
from pathlib import Path

import torch
from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
import flash_attn_2_cuda


def sample(shape, dtype, seed):
    count = math.prod(shape)
    return ((torch.arange(count) * 11 + seed) % 29 - 14).reshape(shape).div(16).to(dtype)


def reference(q, k, v):
    q = q.double().transpose(0, 1)
    k = k.double().transpose(0, 1).repeat_interleave(2, dim=0)
    v = v.double().transpose(0, 1).repeat_interleave(2, dim=0)
    logits = q @ k.transpose(-1, -2) / 8
    nq, nk = q.shape[1], k.shape[1]
    mask = torch.arange(nk)[None, :] > torch.arange(nq)[:, None] + nk - nq
    return (logits.masked_fill(mask, float("-inf")).softmax(-1) @ v).transpose(0, 1)


def check_numerical(actual, expected, dtype):
    actual = actual.cpu().double()
    max_error = (actual - expected).abs().max().item()
    tolerance = 0.004 if dtype == torch.float16 else 0.015
    assert actual.shape == expected.shape and torch.isfinite(actual).all() and max_error <= tolerance
    return max_error


def pointer(tensor):
    return tensor.data_ptr() if tensor is not None else None


def run(args):
    torch.set_num_threads(1)
    device = torch.device("cuda", args.gpu)
    torch.cuda.set_device(device)
    assert torch.cuda.get_device_name(device) == "MetaX C500"
    assert torch._C._GLIBCXX_USE_CXX11_ABI
    assert Path(flash_attn_2_cuda.__file__).resolve() == args.vendor.resolve()
    consumer = ctypes.CDLL(str(args.consumer.resolve()))
    invoke = consumer.run_attention
    invoke.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 9
    invoke.restype = ctypes.c_int
    modes = ("Call", "Make", "DefaultCall", "TypedCall", "TypedPlanRebind")
    entries = list(enumerate(modes))
    if args.typed_only:
        entries = entries[3:]
    elif not args.typed:
        entries = entries[:3]

    report = []
    for dtype in (torch.float16, torch.bfloat16):
        for kvcache in (False, True):
            q_lengths, k_lengths = ((1, 1), (3, 4)) if kvcache else ((2, 3), (4, 3))
            q = sample((sum(q_lengths), 4, 64), dtype, 4 if kvcache else 1)
            ks = sample((sum(k_lengths), 2, 64), dtype, 5 if kvcache else 2)
            vs = sample(ks.shape, dtype, 6 if kvcache else 3)
            keys, vals = ks.split(k_lengths), vs.split(k_lengths)
            want = torch.cat([reference(a, b, c) for a, b, c in zip(q.split(q_lengths), keys, vals)])
            if kvcache:
                q, want = q.reshape(2, 1, 4, 64), want.reshape(2, 1, 4, 64)
            q = q.to(device).contiguous()
            meta1 = torch.tensor(k_lengths if kvcache else (0, 2, 5), dtype=torch.int32, device=device)
            meta2 = None if kvcache else torch.tensor((0, 4, 7), dtype=torch.int32, device=device)
            for paged in (False, True):
                pages = None
                if paged or kvcache:
                    order = (1, 0) if paged else (0, 1)
                    if paged:
                        pages = torch.tensor([[1], [0]], device=device, dtype=torch.int32)
                    width = 256 if paged else 4
                    packed_k, packed_v = (torch.full((2, width, 2, 64), -17, dtype=dtype)
                                          for _ in range(2))
                    for i, row in enumerate(order):
                        packed_k[row, :k_lengths[i]] = keys[i]
                        packed_v[row, :k_lengths[i]] = vals[i]
                else:
                    packed_k, packed_v = ks, vs
                k, v = (t.to(device).contiguous() for t in (packed_k, packed_v))
                direct = (flash_attn_with_kvcache(q, k, v, cache_seqlens=meta1, block_table=pages, causal=True)
                          if kvcache else flash_attn_varlen_func(q, k, v, meta1, meta2, 3, 4,
                                                                block_table=pages, causal=True))
                error = check_numerical(direct, want, dtype)
                stream = torch.cuda.Stream(device=device)
                stream.wait_stream(torch.cuda.current_stream(device))
                for mode, entry in entries:
                    with torch.cuda.stream(stream):
                        out, unused = (torch.full_like(q, float("nan")) for _ in range(2))
                        status = invoke(device.index, dtype == torch.bfloat16, kvcache, mode,
                                        stream.cuda_stream, q.data_ptr(), k.data_ptr(), v.data_ptr(),
                                        meta1.data_ptr(), pointer(meta2), pointer(pages), out.data_ptr(),
                                        unused.data_ptr())
                    stream.synchronize()
                    row = dict(case="kvcache" if kvcache else "varlen", paged=paged,
                               dtype=str(dtype), entry=entry)
                    assert status == 0 and torch.isnan(unused).all(), row
                    actual = out.cpu().contiguous()
                    assert torch.equal(actual.view(torch.int16), direct.cpu().view(torch.int16)), row
                    assert torch.equal(k.cpu(), packed_k) and torch.equal(v.cpu(), packed_v), row
                    bits = bytes(actual.view(torch.uint8).flatten().tolist())
                    report.append(dict(**row, max_fp64_error=error, identical_to_vendor=True,
                                       output_sha256=hashlib.sha256(bits).hexdigest()))
    mappings = {line.split(maxsplit=5)[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                if len(line.split(maxsplit=5)) == 6}
    libraries = {}
    for name, path in (("ops", args.ops), ("rt", args.rt), ("vendor", args.vendor)):
        expected = str(path.resolve())
        mapped = {p for p in mappings if Path(p).name == path.name}
        assert mapped == {expected}, (name, mapped)
        libraries[name] = expected
    print(json.dumps({"device": str(device), "libraries": libraries, "cases": report}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("consumer", "ops", "rt", "vendor"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--gpu", required=True, type=int)
    api = parser.add_mutually_exclusive_group()
    api.add_argument("--typed", action="store_true")
    api.add_argument("--typed-only", action="store_true")
    run(parser.parse_args())
