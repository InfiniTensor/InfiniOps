"""Public INT8 GEMM regression against an independent exact integer dot product."""

import argparse
import ctypes
import json
from pathlib import Path
import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--library", required=True)
p.add_argument("--output", required=True)
args = p.parse_args()
lib = ctypes.CDLL(args.library)
ptr = ctypes.c_void_p
size = ctypes.c_size_t
stride = ctypes.c_ssize_t
fn = lib.check_gemm_public
fn.argtypes = [
    ptr,
    ptr,
    ptr,
    ptr,
    ptr,
    ptr,
    size,
    size,
    size,
    ctypes.c_int,
    stride,
    stride,
    ctypes.c_int,
    ptr,
]
fn.restype = ctypes.c_int
torch.manual_seed(20261125)
counts = {
    "numeric": 0,
    "scalar_crosschecks": 0,
    "graph_replays": 0,
    "overflow_rejections": 0,
}
shapes = [
    (1, 17, 64),
    (2, 3, 32),
    (15, 63, 96),
    (16, 64, 128),
    (17, 65, 32),
    (31, 127, 64),
    (63, 64, 64),
    (64, 63, 64),
    (64, 64, 64),
    (65, 65, 64),
    (127, 129, 128),
    (64, 128, 1024),
    (65, 128, 4096),
    (5, 7, 33),
    (16, 3, 4096),
    (128, 129, 32),
    (256, 128, 128),
    (257, 257, 128),
    (17, 33, 256),
]


def addr(t):
    return None if t is None else t.data_ptr()


def call(a, b, xs, ws, bias, out, code, opt=1):
    return fn(
        addr(out),
        addr(a),
        addr(xs),
        addr(b),
        addr(ws),
        addr(bias),
        a.shape[0],
        b.shape[0],
        a.shape[1],
        code,
        0 if bias is None else bias.stride(0),
        0 if bias is None else bias.stride(1),
        opt,
        torch.cuda.current_stream().cuda_stream,
    )


def oracle(a, b, xs, ws, bias, dtype):
    acc = a.cpu().numpy().astype(np.int64) @ b.cpu().numpy().astype(np.int64).T
    scale = xs.cpu().numpy() * ws.cpu().numpy().T
    result = acc.astype(np.float32) * scale
    if bias is not None:
        result = result + bias.float().cpu().numpy()
    return torch.from_numpy(result).to(dtype=dtype, device="cuda")


def exact(actual, expected, context):
    bits = torch.int32 if actual.dtype == torch.float32 else torch.int16
    if not torch.equal(actual.view(bits), expected.view(bits)):
        fail = {
            "context": context,
            "mismatches": int((actual.view(bits) != expected.view(bits)).sum()),
            "max_abs": float((actual.float() - expected.float()).abs().max()),
        }
        Path(args.output).write_text(
            json.dumps({"passed": False, "counts": counts, "failure": fail}, indent=2)
        )
        raise AssertionError("INT8 GEMM numerical mismatch")


for shape in shapes + [(3, 9, 64), (64, 64, 64)]:
    m, n, k = shape
    unaligned = counts["numeric"] >= len(shapes) * 15
    a = torch.randint(-128, 128, (m, k), dtype=torch.int8, device="cuda")
    b = torch.randint(-128, 128, (n, k), dtype=torch.int8, device="cuda")
    if unaligned:
        aa = torch.empty(a.numel() + 1, dtype=torch.int8, device="cuda")
        bb = torch.empty(b.numel() + 1, dtype=torch.int8, device="cuda")
        aa[1:].copy_(a.flatten())
        bb[1:].copy_(b.flatten())
        a = aa[1:].view(m, k)
        b = bb[1:].view(n, k)
    xs = torch.rand(m, 1, device="cuda") * 0.01
    ws = torch.rand(n, 1, device="cuda") * 0.01
    xs[0] = 0
    ws[0] = -0.01
    for code, dtype in enumerate([torch.float32, torch.float16, torch.bfloat16]):
        for mode in ["none", "row", "column", "full", "scalar"]:
            bias = (
                None
                if mode == "none"
                else torch.randn(
                    (1, n)
                    if mode == "row"
                    else (m, 1)
                    if mode == "column"
                    else (1, 1)
                    if mode == "scalar"
                    else (m, n),
                    dtype=dtype,
                    device="cuda",
                ).expand(m, n)
            )
            store = torch.full((m * n + 2,), -123, dtype=dtype, device="cuda")
            out = store[1:-1].view(m, n)
            expected = oracle(a, b, xs, ws, bias, dtype)
            assert call(a, b, xs, ws, bias, out, code) == 0
            torch.cuda.synchronize()
            exact(
                out,
                expected,
                [shape, str(dtype), mode, "unaligned" if unaligned else "aligned"],
            )
            assert store[0].item() == -123 and store[-1].item() == -123
            if m * n <= 4096:
                reference = torch.empty_like(out)
                assert call(a, b, xs, ws, bias, reference, code, 0) == 0
                torch.cuda.synchronize()
                exact(out, reference, [shape, str(dtype), mode, "original_scalar"])
                counts["scalar_crosschecks"] += 1
            counts["numeric"] += 1

for m, n, k in [
    (17, 65, 96),
    (65, 65, 64),
    (5, 7, 33),
    (1, 128, 1024),
    (257, 257, 128),
    (17, 33, 256),
]:
    for code, dtype in enumerate([torch.float32, torch.float16, torch.bfloat16]):
        a = torch.randint(-128, 128, (m, k), dtype=torch.int8, device="cuda")
        b = torch.randint(-128, 128, (n, k), dtype=torch.int8, device="cuda")
        xs = torch.rand(m, 1, device="cuda") * 0.01
        ws = torch.rand(n, 1, device="cuda") * 0.01
        out = torch.empty(m, n, dtype=dtype, device="cuda")
        assert call(a, b, xs, ws, None, out, code) == 0
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            assert call(a, b, xs, ws, None, out, code) == 0
        for replay in range(5):
            a.random_(-128, 128)
            b.random_(-128, 128)
            if replay == 3:
                a.fill_(-128)
                b.fill_(-128)
            if replay == 4:
                a.zero_()
            xs.uniform_(0.001, 0.01)
            ws.uniform_(0.001, 0.01)
            expected = oracle(a, b, xs, ws, None, dtype)
            graph.replay()
            torch.cuda.synchronize()
            exact(out, expected, [(m, n, k), str(dtype), "graph", replay])
            counts["graph_replays"] += 1

# The public descriptor must reject potential int32 accumulation overflow.
a = torch.zeros((2, 131072), dtype=torch.int8, device="cuda")
b = torch.zeros((3, 131072), dtype=torch.int8, device="cuda")
assert call(
    a,
    b,
    torch.ones(2, 1, device="cuda"),
    torch.ones(3, 1, device="cuda"),
    torch.empty(2, 3, device="cuda"),
    torch.empty(2, 3, device="cuda"),
    0,
) in (1, 2)
counts["overflow_rejections"] += 1
result = {
    "passed": True,
    "counts": counts,
    "oracle": "CPU int64 exact dot; separate float32 scale product and multiplication; exact output bits",
    "includes": "tail shapes, three output types, broadcast biases, unaligned input fallback, canaries and changing graph inputs",
}
Path(args.output).write_text(json.dumps(result, indent=2))
print(json.dumps(result))
