"""Validate the --embedded diagnostic log on the host that loaded CNNL."""
import hashlib
from pathlib import Path
import re
import sys


def require(condition, description):
    if not condition:
        raise ValueError(description)


def check(text):
    # Cast enum values in the qualified CNNL 2.2.14 header.
    promote, store = "cnnlCastDataType type=721", "cnnlCastDataType type=272"
    seen = {}
    paths = set()
    expected = []
    hits = 0
    queue = None
    for line in text.splitlines():
        if line.startswith("shape="):
            require(not expected, "missing vendor call")
            shape, approx, queue, index = re.fullmatch(
                r"shape=(\S+) tanh=([01]) queue=(0x[0-9a-f]+) pass=([01]) "
                r"provider=cambricon\.cnnl\.gelu\.high_precision workspace=\d+", line
            ).groups()
            key = (shape, int(approx), int(index))
            require(key not in seen, "duplicate pass")
            seen[key] = queue
            gelu = f"cnnlActivationForward GELU high tanh={approx}"
            expected = ([gelu] if int(approx) else [promote, gelu, store]) * 2
        elif line.startswith(("cnnlActivationForward ", "cnnlCastDataType ")):
            call, actual, path = re.fullmatch(r"(.+) queue=(\S+) status=0 dso=(.+)", line).groups()
            require(expected and call == expected.pop(0), "vendor call out of order")
            require(queue == actual, "wrong queue")
            hits += 1
            paths.add(Path(path).resolve(strict=True))
    require(not expected and "CNNL GELU embedded PASS" in text, "incomplete run")
    require(len(seen) == 12 and hits == 48, "unexpected call count")
    for shape in ("1x4096x4304", "1x316x10240", "1x17x257"):
        for approx in (0, 1):
            require(seen[shape, approx, 0] != seen[shape, approx, 1], "queue did not change")
    require(len(paths) == 1, "mixed CNNL libraries")
    digest = hashlib.sha256()
    with paths.pop().open("rb") as library:
        for block in iter(lambda: library.read(1024 * 1024), b""):
            digest.update(block)
    require(digest.hexdigest() == "cc7c1a878a936c167e612c09162926b37e17ffc592b38cb8c60ce1aea4abf93b",
            "loaded CNNL differs from the qualified DSO")
    print("PASS 24 GELU + 24 casts on expected queues, CNNL SHA256", digest.hexdigest())


if __name__ == "__main__":
    check(Path(sys.argv[1]).read_text())
