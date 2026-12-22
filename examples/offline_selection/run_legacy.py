"""Isolated trials of the installed legacy consumer on an already reserved device."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from tuning.legacy_search import Trial, select
from tuning.legacy_table import observations, encode


def paired(log, capture):
    rows = {"Call": [], "Make": []}
    if capture:
        rows["Graph"] = []
    for line in log.splitlines():
        if not line.startswith("audited "):
            name, *values = line.split()
            a, b, c, d = map(float, values)
            if not all(0 < x < float("inf") for x in (a,b,c,d)):
                raise ValueError("invalid time")
            rows[name].append((b+c)/(a+d))
    if any(len(values) != 5 for values in rows.values()):
        raise ValueError("missing ABBA observations")
    # Legacy Make has no graph intent bit. Require improvement in both
    # retained and captured use when the original object allows capture.
    if capture:
        rows["Make"] = list(map(max, rows["Make"], rows.pop("Graph")))
    return rows


def run(program, fixture, candidates, output):
    output.mkdir(exist_ok=False)
    env = {k:v for k,v in os.environ.items() if not k.startswith("INFINIOPS_TUNING_")}

    def invoke(stem, pin=False, trace=True, table=None):
        settings = dict(env, INFINIOPS_TUNING_PROFILE="off")
        if trace:
            settings["INFINIOPS_TUNING_DIAGNOSTIC"] = "1"
        if table:
            path = output / (stem + ".iot")
            path.write_bytes(table)
            settings.update(INFINIOPS_TUNING_PROFILE=str(path.resolve()),
                            INFINIOPS_TUNING_SHA256=hashlib.sha256(table).hexdigest())
        result = subprocess.run([program, fixture, "pin" if pin else "auto"], env=settings,
                                capture_output=True, text=True)
        (output / (stem + ".log")).write_text(result.stdout)
        (output / (stem + ".trace")).write_text(result.stderr)
        result.check_returncode()
        if ("audited Call Make" not in result.stdout or "tuning disabled" in result.stderr
                or (not trace and "IOT1 " in result.stderr)):
            raise ValueError("invalid legacy probe")
        return result

    prompt = invoke("discover")
    if fixture == "indexed":
        if "IOT1 " in prompt.stderr:
            raise ValueError("incompatible semantics entered selection")
        return
    observed = observations(prompt.stderr.splitlines())
    by_mode = {chr(k[0]):k.hex() for k in observed[1]}
    if len(observed[1]) != 2 or set(by_mode) != {"C","M"}:
        raise ValueError("expected one exact key per preparation mode")
    capture = "audited graph" in prompt.stdout

    def measure(table, provider, phase):
        stem = str(candidates.index(provider))
        if phase == "verify":
            if "IOT1 " in invoke(stem + "-pin", True, True, table).stderr:
                raise ValueError("explicit provider entered selection")
            result = invoke(stem + "-auto", table=table)
            if capture != ("audited graph" in result.stdout):
                raise ValueError("legacy capture flag changed")
            selected = [line.split()[2:] for line in result.stderr.splitlines()
                        if line.startswith("IOT1 selected ")]
            if len(selected) != len(by_mode):
                raise ValueError("missed or repeatedly prepared selection")
            return dict(selected)
        log = invoke(stem + "-timed", trace=False, table=table).stdout
        data = paired(log, capture)
        return {by_mode[k]: Trial(values[0], tuple(values[1:]), True)
                for k, values in (("C",data["Call"]), ("M",data["Make"]))}

    winners = select(observed, {p:list(by_mode.values()) for p in candidates},
                     measure, confirmations=4, max_ratio=0.99)
    (output / "decisions.json").write_text(json.dumps(winners, indent=2))
    if winners:
        final = invoke("confirmed", table=encode(observed, winners))
        actual = [line.split()[2:] for line in final.stderr.splitlines()
                  if line.startswith("IOT1 selected ")]
        if len(actual) != len(winners) or dict(actual) != winners:
            raise ValueError("final plan selection does not match decisions")
    print(fixture, {k:winners.get(v,"default") for k,v in by_mode.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("fixture", choices=["fused","state","indexed"])
    parser.add_argument("output", type=Path)
    parser.add_argument("providers", nargs="*")
    args = parser.parse_args()
    if len(set(args.providers)) != len(args.providers) or bool(args.providers) != (args.fixture != "indexed"):
        parser.error("provide unique candidate IDs for positive fixtures only")
    run(args.program.resolve(), args.fixture, args.providers, args.output)
