"""Minimal package-owned host bootstrap; normal interpreter teardown is kept.

Platform packages may initialize their frozen host dependencies before CDLL.
The shared runner receives exactly the original CLI after the library path.
"""
import ctypes
import sys

library = ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_LOCAL)
entry = library.infiniops_test_runner_main
entry.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
entry.restype = ctypes.c_int
arguments = [b"runner", *(value.encode() for value in sys.argv[2:])]
argv = (ctypes.c_char_p * len(arguments))(*arguments)
raise SystemExit(entry(len(arguments), argv))
