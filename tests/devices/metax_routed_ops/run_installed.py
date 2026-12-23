"""Run the installed MACA SDK consumer in its vendor Torch host."""

import argparse
import ctypes
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", type=Path)
    parser.add_argument("ordinal", type=int)
    parser.add_argument("pci")
    parser.add_argument("--ops", required=True, type=Path)
    parser.add_argument("--rt", required=True, type=Path)
    args = parser.parse_args()

    import torch

    if torch.cuda.is_initialized() or not torch._C._GLIBCXX_USE_CXX11_ABI:
        raise RuntimeError("Select the pinned MetaX Torch host with C++ ABI 1 before using the device")
    module = ctypes.CDLL(str(args.module.resolve(strict=True)))
    run = module.run_metax_routed_conformance
    run.argtypes = (ctypes.c_int, ctypes.c_char_p)
    run.restype = ctypes.c_int
    expected = {args.ops.resolve(strict=True), args.rt.resolve(strict=True)}

    def verify_loaded():
        loaded = {Path(line.split(maxsplit=5)[5]).resolve()
                  for line in Path("/proc/self/maps").read_text().splitlines()
                  if line.endswith(("/libinfiniops.so", "/libinfinirt.so"))}
        if loaded != expected:
            raise RuntimeError(f"Unexpected InfiniOps/InfiniRT dynamic loader paths: {sorted(loaded)}")

    verify_loaded()
    status = run(args.ordinal, args.pci.encode("ascii"))
    verify_loaded()
    print("Verified selected Ops and fixed RT load paths", flush=True)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
