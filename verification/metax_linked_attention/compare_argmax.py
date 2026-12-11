"""Exercise installed CPU or MetaX Argmax using the shared contract cases."""

import argparse
from contextlib import nullcontext
import ctypes
import json
from pathlib import Path

import torch


def run(args):
    torch.set_num_threads(1)
    device = torch.device("cpu") if args.cpu else torch.device("cuda", args.gpu)
    stream = None
    if not args.cpu:
        torch.cuda.set_device(device)
        if torch.cuda.get_device_name(device) != "MetaX C500":
            raise ValueError("Argmax test requires a MetaX C500")
        stream = torch.cuda.Stream(device=device)
    descriptor = json.loads(args.suite.read_text())
    assert descriptor["contract"] == "infini.argmax@1:Tensor.out"
    cases = descriptor["cases"] + [{
        "name": "strided_negative_axis_and_nan_ties",
        "input": {"values": [2, 7, float("nan"), 7, float("nan"), 1], "shape": [3, 2]},
        "out": {"values": [-99, -99], "expected": [1, 0], "shape": [2, 1]},
        "attributes": {"dim": -1, "keepdim": True},
        "transpose": True,
    }]
    consumer = ctypes.CDLL(str(args.consumer.resolve()))
    invoke = consumer.run_argmax
    invoke.argtypes = ([ctypes.c_int] * 4 + [ctypes.c_bool, ctypes.c_int64,
                      ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_ssize_t), ctypes.c_int,
                      ctypes.POINTER(ctypes.c_size_t)] + [ctypes.c_void_p] * 3)
    invoke.restype = ctypes.c_int
    results = []
    if args.frozen_reference:
        entries = ((0, "FrozenGenerated"),)
    else:
        entries = ((0, "Call"), (1, "Make"))
        if args.cpu:
            entries += ((3, "ExplicitSlot8"),)
        if not args.legacy_only:
            entries += ((2, "TypedPlan"),)
    for dtype_index, dtype in enumerate((torch.float32, torch.float16, torch.bfloat16)):
        for case in cases:
            with torch.cuda.stream(stream) if stream else nullcontext():
                a = case["input"]
                inp = torch.tensor(a["values"], device=device, dtype=dtype).reshape(a["shape"])
                if case.get("transpose"):
                    inp = inp.t()
                attrs = case["attributes"]
                axis = attrs.get("dim")
                keepdim = attrs.get("keepdim", False)
                native = torch.argmax(inp, dim=axis, keepdim=keepdim)
                expected = torch.tensor(case["out"]["expected"], dtype=torch.int64)
                assert torch.equal(native.cpu().flatten(), expected)
                shape = (ctypes.c_size_t * inp.ndim)(*inp.shape)
                strides = (ctypes.c_ssize_t * inp.ndim)(*inp.stride())
                for mode, label in entries:
                    output = torch.full(case["out"]["shape"], -99, dtype=torch.int64, device=device)
                    out_shape = (ctypes.c_size_t * output.ndim)(*output.shape)
                    rc = invoke(-1 if args.cpu else device.index, mode, dtype_index, inp.ndim, keepdim,
                                axis if axis is not None else -(1 << 63), shape, strides,
                                output.ndim, out_shape, inp.data_ptr(), output.data_ptr(),
                                stream.cuda_stream if stream else None)
                    assert rc == 0 and torch.equal(output.cpu().flatten(), expected), (label, case["name"])
                    results.append(dict(case=case["name"], dtype=str(dtype), entry=label,
                                        output=output.cpu().flatten().tolist()))
    maps = {Path(parts[5]).resolve() for line in Path("/proc/self/maps").read_text().splitlines()
            if len(parts := line.split(maxsplit=5)) == 6 and parts[5].startswith("/")}
    expected_ops = set() if args.frozen_reference else {args.ops.resolve()}
    assert {p for p in maps if p.name == "libinfiniops.so"} == expected_ops
    assert {p for p in maps if p.name == "libinfinirt.so"} == {args.rt.resolve()}
    print(json.dumps({"device": str(device), "cases": results}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("consumer", "rt", "suite"):
        parser.add_argument("--" + option, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ops", type=Path)
    mode.add_argument("--frozen-reference", action="store_true")
    device = parser.add_mutually_exclusive_group(required=True)
    device.add_argument("--gpu", type=int)
    device.add_argument("--cpu", action="store_true")
    parser.add_argument("--legacy-only", action="store_true")
    args = parser.parse_args()
    if args.cpu and args.frozen_reference:
        parser.error("CPU tests use the installed SDK")
    run(args)
