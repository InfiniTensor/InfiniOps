"""Run a bounded matrix on a device reserved by the caller. Fail on missing providers."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

# Fixture, dimensions, calls per completed window, number of eager implementations.
CASES = [
    ("rms", 1, 4096, 2048, 3),
    ("rms", 32, 1024, 2048, 3),
    ("rms", 128, 4096, 1024, 3),
    ("rms", 512, 4096, 512, 3),
    ("rms", 257, 1000, 1024, 2),
    ("rms", 1, 8192, 1024, 1),
    ("fused", 1, 4096, 256, 3),
    ("fused", 32, 1024, 256, 3),
    ("fused", 128, 4096, 128, 3),
    ("state", 3, 64, 512, 2),
    ("state", 3, 128, 512, 2),
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_suggestions(source):
    # Only accept a complete run from a trusted local producer. The digest
    # detects truncation and mixing, it does not authenticate the producer.
    limit = 8 << 20
    with source.open("rb") as f:
        data = f.read(limit + 1)
    payload, marker, digest_line = data.rpartition(b"complete ")
    if len(data) > limit or not marker or digest_line != hashlib.sha256(payload).hexdigest().encode() + b"\n":
        raise ValueError("incomplete or corrupt measurement log")
    seeds = {}
    for line in payload.decode().splitlines():
        if line.startswith("suggest "):
            _, key, provider = line.split()
            if (len(seeds) >= 4096 or key in seeds or len(key) > 65536 or len(provider) > 256
                    or not bytes.fromhex(key).startswith(b"suggest-v1/")):
                raise ValueError("invalid suggestion")
            seeds[key] = provider
    return seeds


def verify_coverage(audit, bench):
    audited, measured = [log.split("profile ")[1:] for log in (audit, bench)]
    if len(audited) != 3 or len(measured) != 3:
        raise ValueError("incomplete measurement profiles")
    for first, second in zip(audited, measured):
        checked = sorted(line.split()[1] for line in first.splitlines() if line.startswith("verified "))
        eligible = sorted(line.split()[1] for line in second.splitlines() if line.startswith("eligible "))
        if (first.splitlines()[0] != second.splitlines()[0] or checked != eligible
                or len(set(checked)) != len(checked)):
            raise ValueError("audit and benchmark implementations differ")
        chosen = [line.split()[1] for line in second.splitlines() if line.startswith("selected ")]
        if "default rejected;" in first:
            if chosen or "default rejected;" not in second:
                raise ValueError("inconsistent rejection")
        elif len(chosen) != 1 or chosen[0] not in checked:
            raise ValueError("unverified winner")


def run(executable, library, source=None):
    seeds = read_suggestions(source) if source else {}
    reports = []
    identity = None
    rechecked = 0
    inventory = json.loads(Path(__file__).with_name("expected.json").read_text())
    proposals = "".join(f"{k} {v}\n" for k, v in seeds.items())
    loaded = subprocess.check_output(["ldd", executable], text=True)
    ops = [Path(s.split()[2]).resolve() for s in loaded.splitlines()
           if s.strip().startswith("libinfiniops.so ")]
    if ops != [library.resolve()]:
        raise ValueError("unexpected Ops dependency")
    rt, = [Path(s.split()[2]).resolve() for s in loaded.splitlines()
           if s.strip().startswith("libinfinirt.so ")]
    stamp = "/".join(map(digest, [library, rt, executable]))
    for fixture, rows, width, calls, expected in CASES:
        args = [stamp, fixture, str(rows), str(width), str(calls)]
        audit = subprocess.check_output([executable, "audit", *args], text=True)
        groups = audit.split("profile ")[1:]
        if len(groups) != 3 or any(g.count("\nverified ") != expected for g in groups[:2]):
            raise ValueError("incomplete eager provider coverage")
        # The fixture owns the expected subset, never the search order.
        required = set(inventory[fixture][:expected])
        for group in groups:
            ids = {line.split()[1] for line in group.splitlines() if line.startswith("verified ")}
            wanted = required
            if "default rejected;" in group:
                wanted = required - {group.splitlines()[0].split("default=")[1]}
            if ids != wanted:
                raise ValueError("fixture implementation inventory changed")
        graphs = expected - int("default rejected;" in groups[2])
        if groups[2].count("\nverified ") != graphs or graphs < 1:
            raise ValueError("incomplete replay coverage")
        bench = subprocess.check_output([executable, "bench", *args, "--seeds"],
                                        input=proposals, text=True)
        current = audit.splitlines()[0].split()[1:]
        if identity is None:
            identity = current
        if current != identity or current != bench.splitlines()[0].split()[1:]:
            raise ValueError("mismatched execution identity")
        verify_coverage(audit, bench)
        rechecked += bench.count("\nrecheck ")
        reports.extend([audit, bench])
    if stamp != "/".join(map(digest, [library, rt, executable])):
        raise ValueError("deployment changed during run")
    if source and not rechecked:
        raise ValueError("no matching, eligible suggestions on this target")
    payload = "".join(reports)
    print(payload, end="")
    print("complete", hashlib.sha256(payload.encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("--reuse-from", type=Path)
    cli = parser.parse_args()
    run(cli.executable.resolve(), cli.library.resolve(), cli.reuse_from)
