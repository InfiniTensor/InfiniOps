"""Check fixed InfiniLM's Python Cat path through an installed Ascend wheel."""

import argparse
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import sys

from probe_metax_lm_checkpoint import verify_import
from probe_metax_published_lm import verify_ascend_device


def run(args):
    verify_ascend_device(args.device, args.pci_bdf)
    sys.path.insert(0, str(args.site))
    from infinilm import _core as lm

    libraries = verify_import(args.site)
    if libraries != json.loads(args.library_lock.read_bytes()):
        raise ValueError("InfiniLM libraries differ from the expected wheel")
    device = lm.device("ascend", args.device)
    lm.set_device(device)
    dtype = getattr(lm, args.dtype)
    bytes_per_element = 4 if args.dtype == "float32" else 2

    def raw(tensor):
        host = tensor.to(lm.device("cpu"))
        lm.sync_device()
        return ctypes.string_at(host.data_ptr(), host.numel() * bytes_per_element)

    rows = [[[1], [5]], [[2, 3], [6, 7]], [[4], [8]]]
    inputs = [lm.from_list(row, dtype=dtype).to(device) for row in rows]
    result = lm.cat(inputs, dim=-1)
    if tuple(result.shape) != (2, 4) or result.dtype != dtype or result.device != device:
        raise ValueError("InfiniLM Cat changed output metadata")
    expected = lm.from_list([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=dtype)
    data = raw(result)
    if data != raw(expected):
        raise ValueError("InfiniLM Cat output differs")
    for tensor, row in zip(inputs, rows):
        if raw(tensor) != raw(lm.from_list(row, dtype=dtype)):
            raise ValueError("InfiniLM Cat modified an input")
    print(json.dumps({"status": "PASS", "dtype": args.dtype, "result_sha256": sha256(data).hexdigest(),
                      "libraries": libraries}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--library-lock", type=Path, required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--pci-bdf", required=True)
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), required=True)
    run(parser.parse_args())
