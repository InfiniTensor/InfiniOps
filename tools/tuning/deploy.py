"""Tune a single-device deployment offline. The command must check its result
and print {"result": <deterministic digest>, "elapsed_ns": <completed time>}.
Time the actual serving path, including preparation only where it happens.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from legacy_table import encode, execution_mode, observations


def environment(path, trace=False):
    env = dict(os.environ, INFINIOPS_TUNING_DIAGNOSTIC=str(int(trace)))
    env["INFINIOPS_TUNING_PROFILE"] = "off"
    env.pop("INFINIOPS_TUNING_SHA256", None)
    if path and path.is_file():
        env["INFINIOPS_TUNING_PROFILE"] = str(path)
        env["INFINIOPS_TUNING_SHA256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return env


def sample(command, path=None, trace=False, expected=None):
    run = subprocess.run(command, env=environment(path, trace), check=True,
                         capture_output=True, text=True)
    data = json.loads(run.stdout.strip().splitlines()[-1])
    result, ns = data["result"], data["elapsed_ns"]
    if not isinstance(result, str) or not result or (expected is not None and result != expected):
        raise ValueError("benchmark result changed")
    if type(ns) not in (float, int) or not math.isfinite(ns) or ns <= 0:
        raise ValueError("expected a positive completed duration in ns")
    return result, ns, run.stderr.splitlines()


def tune(command, output, mode):
    reference, _, trace = sample(command, trace=True)
    observed = observations(trace)
    candidates = set()
    for line in trace:
        if line.startswith("IOT1 candidate "):
            _, _, key, provider = line.split()
            if execution_mode(bytes.fromhex(key)) == mode:
                candidates.add((key, provider))

    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "trial.iot"

        def verify(routes):
            path.write_bytes(encode(observed, routes))
            _, _, evidence = sample(command, path, True, reference)
            hits = set()
            for line in evidence:
                if line.startswith("IOT1 selected "):
                    _, _, key, provider = line.split()
                    hits.add((key, provider))
                if line.startswith("IOT1 unsupported "):
                    return False
            return hits == set(routes.items())

        def compare():
            a, b, c, d = (sample(command, p, expected=reference)[1]
                          for p in (None, path, path, None))
            return (b + c) / (a + d)

        # Change one key at a time. Check the combined holdout separately.
        winners, scores = {}, {}
        for key, provider in sorted(candidates):
            if not verify({key: provider}):
                continue
            score = compare()
            if score < scores.get(key, 1.0):
                winners[key], scores[key] = provider, score
        if winners and verify(winners) and compare() < 1:
            os.replace(path, output)
            print(f"installed {len(winners)} decisions")
        else:
            output.unlink(missing_ok=True)
            print("kept defaults")


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["tune", "run", "clear"])
    default = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "infiniops"
    parser.add_argument("--dir", type=Path, default=default)
    parser.add_argument("--mode", choices=["eager", "graph"], default="eager")
    flags, command = (argv[:argv.index("--")], argv[argv.index("--")+1:]) if "--" in argv else (argv, [])
    args = parser.parse_args(flags)
    path = args.dir.resolve() / (args.mode + ".iot")
    if args.action == "clear":
        if command:
            parser.error("clear takes no command")
        for name in ("graph.iot", "eager.iot"):
            (path.parent / name).unlink(missing_ok=True)
    elif not command:
        parser.error("expected -- COMMAND [ARGS...]")
    elif args.action == "run":
        return subprocess.call(command, env=environment(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        tune(command, path, 1 if args.mode == "eager" else 2)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
