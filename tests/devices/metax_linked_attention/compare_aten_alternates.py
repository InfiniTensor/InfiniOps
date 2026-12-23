"""Compare fixed SDKs through the explicit Add, GEMM and RotaryEmbedding ATen slots."""

import argparse
from contextlib import nullcontext
import ctypes
import hashlib
import json
from pathlib import Path

import torch


def vectors(operation, mode, interleaved):
    if operation == 2:
        query = [9, 1, 2, 3, 4, 11, 77, 78, 8, -1, 0, 2, -3, 12, 79, 80]
        key = [7, 2, -1, 1, -2, 13, 67, 68, 6, 1, 0, 3, 5, 14, 69, 70]
        cache = [1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, -1]

        def rotated(source):
            out = list(source)
            for token, position in enumerate((1, 2)):
                pairs = ((0, 1), (2, 3)) if interleaved else ((0, 2), (1, 3))
                for i, (left, right) in enumerate(pairs):
                    j, k = 8 * token + 1 + left, 8 * token + 1 + right
                    cosine, sine = cache[4 * position + i], cache[4 * position + i + 2]
                    if interleaved:
                        sine = -sine
                    out[j] = source[j] * cosine - source[k] * sine
                    out[k] = source[k] * cosine + source[j] * sine
            return out

        return (query, key, cache), (rotated(query), rotated(key), cache)

    short = mode in (3, 4)
    a = [2, -1, 4, 71, 1, 3, 2, 72]
    if operation == 0:
        b, y = [1, 2, -2], [-71] * 10
        expected = y.copy()
        for row in range(2):
            for col in range(3):
                expected[row * 5 + col] = a[row * 4 + col] + (1.0 if short else -0.5) * b[col]
    else:
        b = [1, 2, 81, 82, 0, -1, 83, 84, 3, 1, 85, 86] if short else [1, 0, 3, 83, 2, -1, 1, 84]
        y = [-71] * 6
        expected = y.copy()
        for row in range(2):
            for col in range(2):
                dot = sum(a[row * 4 + k] * (b[k * 4 + col] if short else b[col * 4 + k])
                          for k in range(3))
                expected[row * 3 + col] = dot if short else 0.5 * dot
    return (a, b, y), (a, b, expected)


def run(args):
    torch.set_num_threads(1)
    device = torch.device("cpu" if args.gpu is None else f"cuda:{args.gpu}")
    stream = None
    if args.gpu is not None:
        torch.cuda.set_device(device)
        if torch.cuda.get_device_name(device) != "MetaX C500":
            raise ValueError("ATen comparison requires a MetaX C500")
        stream = torch.cuda.Stream(device=device)
    invoke = ctypes.CDLL(str(args.consumer.resolve())).run_aten_alternate
    invoke.argtypes = [ctypes.c_int] * 4 + [ctypes.c_bool] + [ctypes.c_void_p] * 5
    invoke.restype = ctypes.c_int
    rows = []
    operations = ("Add", "Gemm", "RotaryEmbedding")
    dtypes = (torch.float32, torch.float16, torch.bfloat16, torch.float64)
    for op, name in enumerate(operations):
        modes = ((0, "Call"), (1, "Make"))
        if op < 2:
            modes += ((3, "CallShort"), (4, "MakeShort"))
        if args.typed:
            modes += ((2, "TypedPlan"),)
        variants = (False, True) if op == 2 else (False,)
        for dtype_index, dtype in enumerate(dtypes if op == 1 else dtypes[:3]):
            for interleaved in variants:
                for mode, label in modes:
                    inputs, expected = vectors(op, mode, interleaved)
                    tensors = [torch.tensor(values, device=device,
                                            dtype=torch.float32 if op == 2 and i == 2 else dtype)
                               for i, values in enumerate(inputs)]
                    positions = torch.tensor([1, 2], device=device, dtype=torch.int64)
                    if stream is not None:
                        torch.cuda.current_stream(device).synchronize()
                    current = torch.cuda.current_stream(device) if stream is not None else None
                    scope = torch.cuda.stream(stream) if stream is not None and mode != 2 else nullcontext()
                    with scope:
                        rc = invoke(-1 if args.gpu is None else args.gpu,
                                    op, mode, dtype_index, interleaved, *(t.data_ptr() for t in tensors),
                                    positions.data_ptr(), stream.cuda_stream if stream is not None else None)
                    if stream is not None:
                        stream.synchronize()
                        if torch.cuda.current_stream(device) != current:
                            raise ValueError("ATen adapter did not restore the current stream")
                    host = [tensor.cpu() for tensor in tensors]
                    if rc or [tensor.tolist() for tensor in host] != list(expected):
                        raise ValueError(f"Incorrect fixture on {device}: {name} {dtype} {label}")
                    rows.append({"operation": name, "mode": label, "dtype": str(dtype),
                                 "interleaved_inverse": interleaved, "sha256": [
                                     hashlib.sha256(bytes(tensor.view(torch.uint8).tolist())).hexdigest()
                                     for tensor in host]})
    rejected = []
    if args.typed:
        for op, dtype_id, dtype in ((1, 4, torch.int32), (2, 3, torch.float64)):
            sizes = (8, 8, 6) if op == 1 else (16, 16, 12)
            tensors = [torch.empty(size, device=device,
                                   dtype=torch.float32 if op == 2 and i == 2 else dtype)
                       for i, size in enumerate(sizes)]
            positions = torch.empty(2, device=device, dtype=torch.int64)
            rc = invoke(-1 if args.gpu is None else args.gpu, op, 5, dtype_id, False,
                        *(t.data_ptr() for t in tensors), positions.data_ptr(),
                        stream.cuda_stream if stream is not None else None)
            if rc:
                raise ValueError(f"Typed route accepted {operations[op]} {dtype} on {device}")
            rejected.append({"operation": operations[op], "dtype": str(dtype)})
    maps = {Path(parts[5]).resolve() for line in Path("/proc/self/maps").read_text().splitlines()
            if len(parts := line.split(maxsplit=5)) == 6 and parts[5].startswith("/")}
    if {p for p in maps if p.name == "libinfiniops.so"} != {args.ops.resolve()}:
        raise ValueError("ATen consumer mapped a different InfiniOps SDK")
    if {p for p in maps if p.name == "libinfinirt.so"} != {args.rt.resolve()}:
        raise ValueError("ATen consumer mapped a different InfiniRT")
    print(json.dumps({"device": str(device), "cases": rows, "typed_rejections": rejected}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("consumer", "ops", "rt"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--typed", action="store_true")
    run(parser.parse_args())
