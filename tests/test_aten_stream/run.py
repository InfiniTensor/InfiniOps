"""Check current and explicit InfiniRT stream submissions through the public API."""
import argparse
from contextlib import nullcontext
import ctypes as ct
import importlib
from pathlib import Path

import torch


@torch.no_grad()
def exercise(library, device):
    api = None if device.type == "cpu" else getattr(torch, device.type)
    index = device.index or 0
    if api:
        api.set_device(device)
    call = ct.CDLL(str(Path(library).resolve())).check_stream
    call.argtypes = [ct.c_int] * 5 + [ct.c_void_p] * 5
    call.restype = ct.c_char_p
    caller = api.Stream() if api else None
    with api.stream(caller) if api else nullcontext():
        for pitch in (128, 136):
            rows, width = 128, 128
            x = torch.full((rows, pitch), 0.5, dtype=torch.bfloat16, device=device)[:, :width]
            bias = torch.full((width,), 0.25, dtype=x.dtype, device=device)
            y, pre = (torch.empty((rows, width), device=device, dtype=x.dtype) for _ in range(2))
            snapshots = torch.empty((4, rows, width), device=device, dtype=x.dtype)
            for explicit in (False, True):
                y.zero_()
                pre.zero_()
                snapshots.zero_()
                if api:
                    caller.synchronize()
                error = call(index, explicit, rows, width, x.stride(0),
                             *(t.data_ptr() for t in (x, bias, y, pre, snapshots)))
                if error:
                    raise RuntimeError(error.decode())
                if api and api.current_stream() != caller:
                    raise RuntimeError("operator changed caller stream")
                if explicit and not api:
                    print("PASS CPU rejected non-null stream")
                    continue
                results = snapshots if explicit else (y, pre)
                value = torch.tensor(0.75)
                expected = (value * torch.sigmoid(value * 1.702), value)
                for i, t in enumerate(results):
                    torch.testing.assert_close(t.cpu().float(), expected[i % 2].expand(rows, width),
                                               atol=0.004, rtol=0.0)
                print("PASS", device, "explicit" if explicit else "current",
                      "pitch", pitch, "direct and prepared")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True)
    parser.add_argument("--library", required=True)
    opts = parser.parse_args()
    kind = opts.device.split(":")[0]
    if kind in ("mlu", "npu"):
        importlib.import_module("torch_" + kind)
    exercise(opts.library, torch.device(opts.device))
