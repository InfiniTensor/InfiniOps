"""Check an installed selector. Synthetic tables are private to temporary test processes."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def check(sdk, executable, measured):
    sys.path.insert(0, str(sdk / "share/InfiniOps/tools/tuning"))
    from legacy_table import decode, encode, observations

    def launch(mask, profile=None, corrupt=False):
        env = dict(os.environ, INFINIOPS_TUNING_DIAGNOSTIC="1", INFINIOPS_TUNING_PROFILE="off")
        env.pop("INFINIOPS_TUNING_SHA256", None)
        if profile is not None:
            env["INFINIOPS_TUNING_PROFILE"] = str(profile)
            digest = hashlib.sha256(profile.read_bytes()).hexdigest()
            env["INFINIOPS_TUNING_SHA256"] = "0" * 64 if corrupt else digest
        proc = subprocess.run([executable, str(mask)], env=env, capture_output=True,
                              text=True, timeout=30)
        if proc.returncode:
            raise RuntimeError(proc.stderr[-1200:])
        if corrupt and "InfiniOps tuning disabled" not in proc.stderr:
            raise RuntimeError("Expected digest rejection")
        print("mask", mask, proc.stdout.strip().replace("\n", " / "))
        return proc.stderr.splitlines()

    trace = launch(0)
    target, keys = observations(trace)
    # Only the first occurrence of each direction/lifetime is the [113, 2048]
    # request. The other observations are the fallback and attribute checks.
    bits = {}
    for line in trace:
        if not line.startswith("IOT1 candidate "):
            continue
        _, _, key, provider = line.split()
        axis = {b"m": 0, b"c": 2}[bytes.fromhex(key)[:1]]
        direction = {"example.train.fused_sum": 0, "example.train.row_grad": 1}[provider]
        bits.setdefault(1 << (axis + direction), (key, provider))
    if len(bits) != 4 or len({k for k, _ in bits.values()}) != 4:
        raise RuntimeError("Expected four distinct eager candidate keys")
    with tempfile.TemporaryDirectory() as tmp:
        fixture = Path(tmp) / "fixture.iot"
        for mask in (1, 2, 4, 8, 9, 6, 15):
            choices = dict(pair for bit, pair in bits.items() if bit & mask)
            fixture.write_bytes(encode((target, keys), choices))
            selected = launch(mask, fixture)
            hits = {tuple(line.split()[2:]) for line in selected if line.startswith("IOT1 selected ")}
            if hits != set(choices.items()):
                raise RuntimeError("Unexpected dispatch evidence")
        launch(0, fixture, corrupt=True)
        fixture.write_bytes(encode((target + b"-other", keys), choices))
        launch(0, fixture)
    if measured is not None:
        identity, mode, choices = decode(measured.read_bytes())
        if identity != target or mode != 1 or not set(choices.items()).issubset(bits.values()):
            raise RuntimeError("Unexpected measured table. Use a dedicated example directory.")
        mask = sum(bit for bit, (key, name) in bits.items() if choices.get(key) == name)
        print("Measured decisions", len(choices))
        launch(mask, measured)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdk", type=Path)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--measured", type=Path)
    args = parser.parse_args()
    check(args.sdk.resolve(), args.executable.resolve(), args.measured)
