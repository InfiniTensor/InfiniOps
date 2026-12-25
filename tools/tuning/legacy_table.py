#!/usr/bin/env python3
"""Package measured, exact-key decisions from one deployment. Offline only."""
import argparse
import hashlib
import json
from pathlib import Path
import struct


def execution_mode(raw):
    # Metadata and optional alias suffix are opaque. Preserve every byte.
    if raw[:1] not in {b"C", b"M", b"I", b"c", b"m", b"i"} or raw[1:5] != b"IOK1":
        raise ValueError("unknown preparation/key format")
    return 1 if raw[:1].islower() else 2


def observations(lines):
    entries = {}
    for line in lines:
        if not line.startswith("IOT1 observed "):
            continue
        _, _, key, target = line.split()
        raw = bytes.fromhex(key)
        execution_mode(raw)
        entries.setdefault(bytes.fromhex(target), set()).add(raw)
    if len(entries) != 1:
        raise ValueError("expected observations from exactly one target")
    return next(iter(entries.items()))


def encode(observed, winners):
    target, keys = observed

    def field(data, limit):
        if not 0 < len(data) <= limit:
            raise ValueError("field outside IOT1 limits")
        return struct.pack("<I", len(data)) + data

    if not isinstance(winners, dict) or not 0 < len(winners) <= 4096:
        raise ValueError("expected a nonempty set of confirmed winners")
    # I/i: immediate, C/c: cached, M/m: retained. Uppercase requires capture.
    # A table has exactly one execution scope. An eager-only adapter
    # cannot authorize a replacement for a capturable object.
    modes = {execution_mode(bytes.fromhex(key)) for key in winners}
    if len(modes) != 1:
        raise ValueError("cannot mix eager and graph-qualified decisions")
    data = bytearray(b"IOT1" + field(target, 4096) + struct.pack("<IQI", modes.pop(), 0, len(winners)))
    for key, provider in sorted(winners.items()):
        raw = bytes.fromhex(key)
        if raw.hex() != key or raw not in keys:
            raise ValueError("unobserved or noncanonical workload")
        data += field(raw, 16384) + field(provider.encode("ascii"), 256)
        if len(data) > 1024 * 1024:
            raise ValueError("table too large")
    return data


def decode(data):
    """Parse only canonical, bounded deployment tables emitted by encode()."""
    if len(data) > 1024 * 1024 or data[:4] != b"IOT1":
        raise ValueError("bad deployment table")
    pos = 4

    def take(n):
        nonlocal pos
        if n > len(data) - pos:
            raise ValueError("truncated deployment table")
        pos += n
        return data[pos - n:pos]

    def field():
        return take(int.from_bytes(take(4), "little"))

    target = field()
    mode, reserved, count = struct.unpack("<IQI", take(16))
    if not 0 < count <= 4096 or reserved:
        raise ValueError("bad deployment header")
    routes = unique([(field().hex(), field().decode("ascii")) for _ in range(count)])
    if encode((target, {bytes.fromhex(k) for k in routes}), routes) != data:
        raise ValueError("noncanonical deployment table")
    return target, mode, routes


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("decisions", type=Path, help="JSON mapping observed key hex to provider ID")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.trace.open() as source:
        data = encode(observations(source), json.loads(args.decisions.read_text(), object_pairs_hook=unique))
    args.output.write_bytes(data)
    print(hashlib.sha256(data).hexdigest())
