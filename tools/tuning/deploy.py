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
import time
from collections import Counter
from contextlib import redirect_stdout

if __package__:
    from .legacy_table import decode, encode, execution_mode, observations
else:
    from legacy_table import decode, encode, execution_mode, observations


def environment(path, trace=False):
    env = dict(os.environ, INFINIOPS_TUNING_DIAGNOSTIC=str(int(trace)))
    env["INFINIOPS_TUNING_PROFILE"] = "off"
    env.pop("INFINIOPS_TUNING_SHA256", None)
    if path and path.is_file():
        env["INFINIOPS_TUNING_PROFILE"] = str(path)
        env["INFINIOPS_TUNING_SHA256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return env


def sample(command, path=None, trace=False, expected=None, timeout=None):
    run = subprocess.run(command, env=environment(path, trace), check=True,
                         capture_output=True, text=True, timeout=timeout)
    data = json.loads(run.stdout.strip().splitlines()[-1])
    result, ns = data["result"], data["elapsed_ns"]
    if not isinstance(result, str) or not result or (expected is not None and result != expected):
        raise ValueError("benchmark result changed")
    if type(ns) not in (float, int) or not math.isfinite(ns) or ns <= 0:
        raise ValueError("expected a positive completed duration in ns")
    return result, ns, run.stderr.splitlines()


def tune(command, output, mode, *, max_trials=8, seconds=60, min_gain=0.02, refresh=False):
    """Measure a replay-safe benchmark only. Never replay a live user call."""
    if max_trials < 1 or not 0 < seconds < math.inf or not 0 <= min_gain < 1:
        raise ValueError("invalid tuning budget or gain")
    deadline = time.monotonic() + seconds

    def run(path=None, trace=False, expected=None):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(command, seconds)
        return sample(command, path, trace, expected, timeout=remaining)

    reference, _, trace = run(trace=True)
    target, keys = observations(trace)
    previous = {}
    if output.exists():
        if output.stat().st_size > 1024 * 1024:
            raise ValueError("oversized deployment table")
        saved_target, saved_mode, previous = decode(output.read_bytes())
        if (saved_target, saved_mode) != (target, mode):
            raise ValueError("deployment target or mode changed, select another --dir or clear")

    hot = Counter()
    candidates = set()
    for line in trace:
        if line.startswith("IOT1 observed "):
            hot[line.split()[2]] += 1
        if line.startswith("IOT1 candidate "):
            _, _, key, provider = line.split()
            raw = bytes.fromhex(key)
            if raw in keys and execution_mode(raw) == mode and (refresh or key not in previous):
                candidates.add((key, provider))
    # Unseen keys belong to the same validated deployment. Keep their decisions
    # without using them to satisfy the hit check for this workload.
    seen = {key.hex() for key in keys}
    universe = (target, keys | {bytes.fromhex(k) for k in previous})
    baseline = output if previous else None
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "trial.iot"

        def verify(routes):
            path.write_bytes(encode(universe, routes))
            _, _, evidence = run(path, True, reference)
            hits = set()
            for line in evidence:
                if line.startswith("IOT1 selected "):
                    _, _, key, provider = line.split()
                    hits.add((key, provider))
                if line.startswith("IOT1 unsupported "):
                    return False
            return hits == {(k, v) for k, v in routes.items() if k in seen}

        def compare():
            # ABBA pairs resist drift. Both pairs must meet the gain floor.
            a, b, c, d = (run(p, expected=reference)[1]
                          for p in (baseline, path, path, baseline))
            return max(b / a, c / d)

        winners, scores = {}, {}
        order = sorted(candidates, key=lambda pair: (-hot[pair[0]], pair))
        for key, provider in order[:max_trials]:
            if previous.get(key) == provider or not verify({**previous, key: provider}):
                continue
            score = compare()
            if score < scores.get(key, 1.0 - min_gain):
                winners[key], scores[key] = provider, score
        if winners and verify({**previous, **winners}) and compare() < 1.0 - min_gain:
            os.replace(path, output)
            print(f"installed {len(winners)} decisions")
        else:
            print("kept existing profile" if previous else "kept defaults")


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["tune", "run", "clear"])
    default = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "infiniops"
    parser.add_argument("--dir", type=Path, default=default)
    parser.add_argument("--mode", choices=["eager", "graph"], default="eager")
    parser.add_argument("--max-trials", type=int, default=8, help="candidate/key pairs per pass")
    parser.add_argument("--seconds", type=float, default=60, help="total replay budget")
    parser.add_argument("--min-gain", type=float, default=0.02, help="minimum fractional time saving")
    parser.add_argument("--refresh", action="store_true", help="also challenge previously selected routes")
    parser.add_argument("--calibrate", metavar="BENCHMARK", help="run a separate replay-safe executable before launch")
    flags, command = (argv[:argv.index("--")], argv[argv.index("--")+1:]) if "--" in argv else (argv, [])
    args = parser.parse_args(flags)
    if args.calibrate is not None and (not args.calibrate or args.action != "run"):
        parser.error("--calibrate needs a separate benchmark for run")
    if args.max_trials < 1 or not 0 < args.seconds < math.inf or not 0 <= args.min_gain < 1:
        parser.error("invalid tuning budget or gain")
    path = args.dir.resolve() / (args.mode + ".iot")
    if args.action == "clear":
        if command:
            parser.error("clear takes no command")
        for name in ("graph.iot", "eager.iot"):
            (path.parent / name).unlink(missing_ok=True)
    elif not command:
        parser.error("expected -- COMMAND [ARGS...]")
    elif args.action == "run" and not args.calibrate:
        return subprocess.call(command, env=environment(path))
    else:
        # Training, RNG and in-place workloads may have side effects. Only
        # the separately supplied calibration process is ever replayed.
        automatic = args.action == "run"
        replay = [args.calibrate] if automatic else command
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with redirect_stdout(sys.stderr if automatic else sys.stdout):
                tune(replay, path, 1 if args.mode == "eager" else 2, max_trials=args.max_trials,
                     seconds=args.seconds, min_gain=args.min_gain, refresh=args.refresh)
        except (OSError, ValueError, subprocess.SubprocessError, IndexError, KeyError, TypeError) as error:
            if not automatic:
                if isinstance(error, subprocess.TimeoutExpired):
                    print("tuning budget exhausted, profile unchanged", file=sys.stderr)
                    return 124
                raise
            print(f"calibration failed, using defaults ({error})", file=sys.stderr)
            path = None
        if automatic:
            return subprocess.call(command, env=environment(path))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
