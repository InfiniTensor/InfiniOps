"""Replace the CMake driver for an explicitly selected host compilation."""

import os
import sys

if __name__ == "__main__":
    compiler, original, *flags = sys.argv[1:]
    os.execv(compiler, [compiler, *flags])
