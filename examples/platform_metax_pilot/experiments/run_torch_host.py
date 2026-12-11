import argparse
import ctypes
import os
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description="Run the installed MetaX mixed Graph fixture")
    parser.add_argument("library", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not args.output.is_dir():
        parser.error("the output directory must already exist")

    torch.set_num_threads(1)
    if torch.cuda.get_device_name(7) != "MetaX C500":
        raise RuntimeError("The fixture requires the admitted physical MetaX card 7")
    torch.cuda.set_device(7)
    library = ctypes.CDLL(str(args.library.resolve()))
    entry = library.run_mixed_graph
    entry.argtypes = [ctypes.c_char_p]
    entry.restype = ctypes.c_int
    return entry(os.fsencode(args.output.resolve()))


if __name__ == "__main__":
    raise SystemExit(main())
