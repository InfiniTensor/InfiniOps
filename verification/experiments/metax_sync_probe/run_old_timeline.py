"""Run the fixed request timeline with an optional per-call synchronization ledger."""

import argparse
import ctypes
import os
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--timeline", required=True, type=Path)
    parser.add_argument("--sync-ledger", type=Path)
    args, timeline_args = parser.parse_known_args()
    if "--trace" in timeline_args:
        parser.error("the synchronization probe must run without the full tracer")
    timeline = runpy.run_path(str(args.timeline))
    entry = timeline["main"]
    if args.sync_ledger is not None:
        process = ctypes.CDLL(None)
        begin = process.infiniops_sync_probe_begin
        begin.argtypes = []
        begin.restype = ctypes.c_int
        finish = process.infiniops_sync_probe_finish
        finish.argtypes = [ctypes.c_char_p]
        finish.restype = ctypes.c_int
        original_screen = entry.__globals__["screen"]

        def screen(*values):
            if begin() != 0:
                raise RuntimeError("could not start synchronization recorder")
            try:
                return original_screen(*values)
            finally:
                if finish(os.fsencode(args.sync_ledger.resolve())) != 0:
                    raise RuntimeError("could not write synchronization ledger")

        entry.__globals__["screen"] = screen
    sys.argv = [str(args.timeline), *timeline_args]
    entry()


if __name__ == "__main__":
    main()
