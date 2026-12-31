"""Check whether a target PyTorch build preserves floating state on a round trip."""
import argparse
from contextlib import nullcontext
import importlib
import json
from pathlib import Path

import torch

DTYPES = ("float16", "bfloat16", "float32", "float64")


def sentinels(dtype):
    # Include the least significant bit of ordinary values, avoiding NaNs,
    # denormals, and values that overflow if arithmetic is performed.
    eps = torch.finfo(dtype).eps
    return torch.tensor([0., -0., 1., 1. + eps, -1. - eps, .5 + eps / 2, 2. + 2 * eps],
                        dtype=dtype, device="cpu")


def bits(tensor):
    return bytes(tensor.contiguous().view(torch.uint8).tolist()).hex()


def probe(device):
    """Run on the selected device and a distinct stream, outside the operator process."""
    device = torch.device(device)
    stream = nullcontext()
    if device.type != "cpu":
        if device.index is None:
            raise ValueError("accelerator device must include an index")
        api = getattr(torch, device.type)
        api.set_device(device)
        stream = api.stream(api.Stream())
    rows = {}
    with stream:
        for name in DTYPES:
            x = sentinels(getattr(torch, name))
            y = x.to(device, copy=True)
            if y.device.type != device.type or (device.type != "cpu" and y.device != device):
                raise ValueError("device substitution during storage probe")
            returned = y.cpu()
            if returned.dtype != x.dtype or returned.shape != x.shape:
                raise ValueError("unexpected storage conversion")
            rows[name] = dict(expected=bits(x), observed=bits(returned))
    return dict(torch=str(torch.__version__), device=str(device), samples=rows)


def mismatches(report, version, device):
    if report.get("device") != device or report.get("torch") != version:
        raise ValueError("storage probe target differs from operator run")
    samples = report.get("samples", {})
    if set(samples) != set(DTYPES):
        raise ValueError("incomplete storage probe")
    blocked = set()
    for name, row in samples.items():
        expected = bits(sentinels(getattr(torch, name)))
        observed = row.get("observed")
        if (row.get("expected") != expected or not isinstance(observed, str)
                or len(observed) != len(expected) or bytes.fromhex(observed).hex() != observed):
            raise ValueError("invalid storage probe bytes")
        if observed != expected:
            blocked.add(name)
    return blocked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, help="PyTorch device, including accelerator index")
    parser.add_argument("--extension", help="Vendor PyTorch extension to load before probing")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.extension:
        importlib.import_module(args.extension)
    result = probe(args.device)
    args.output.write_text(json.dumps(result, sort_keys=True) + "\n")
    print("Non-preserving dtypes", sorted(mismatches(result, result["torch"], result["device"])))
