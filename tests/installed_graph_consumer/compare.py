"""Strict raw observation comparison; success text alone is insufficient."""

import argparse
import hashlib
import json
from pathlib import Path


PHASES = {"warmup", "replay0", "replay1", "eager_rebound", "replay2_after_rebind"}
STAGES = {"gemm", "rms", "add"}


def fields(line):
    result = {}
    for part in line.split():
        if "=" not in part:
            continue
        name, value = part.split("=", 1)
        if not name or not value:
            raise AssertionError("malformed protocol field")
        if name in result:
            raise AssertionError(f"duplicate protocol field: {name}")
        result[name] = value
    return result


def read_log(path):
    text = Path(path).read_text()
    lines = text.splitlines()
    if not (not any(line.startswith("FAIL ") for line in lines)):
        raise AssertionError("failure in log")
    successes = [fields(line) for line in lines if line.startswith("PASS mixed_graph ")]
    if not (len(successes) == 1):
        raise AssertionError("missing/duplicate PASS")
    success = successes[0]
    for name, value in {
        "replays": "3",
        "observations": "15",
        "capture_no_execute": "1",
        "scalars_frozen": "1",
        "rebind_does_not_update_graph": "1",
        "no_retry": "1",
        "no_capture_allocator": "1",
    }.items():
        if not (success.get(name) == value):
            raise AssertionError(f"missing protocol check: {name}")
    graphs = [fields(line) for line in lines if line.startswith("GRAPH ")]
    if not (len(graphs) == 1):
        raise AssertionError()
    graph = graphs[0]
    if not (int(graph["nodes"]) >= 3 and int(graph["edges"]) >= 2):
        raise AssertionError()
    if not (graph["dependency_paths"] == "verified"):
        raise AssertionError()
    if not (all(int(graph[stage + "_kernels"]) >= 1 for stage in STAGES)):
        raise AssertionError()
    observations = {}
    for line in lines:
        if not line.startswith("DATA "):
            continue
        _, phase, stage, *values = line.split()
        key = phase + "/" + stage
        if not (key not in observations):
            raise AssertionError(f"duplicate observation: {key}")
        if not (len(values) == 48):
            raise AssertionError()
        if not (all(len(x) == 8 and 0 <= int(x, 16) <= 0xFFFFFFFF for x in values)):
            raise AssertionError()
        observations[key] = values
    if not (set(observations) == {a + "/" + b for a in PHASES for b in STAGES}):
        raise AssertionError()
    if not (observations["replay0/add"] != observations["replay1/add"]):
        raise AssertionError("stale input")
    if not (observations["replay1/add"] != observations["replay2_after_rebind/add"]):
        raise AssertionError()
    libraries = [line[8:] for line in lines if line.startswith("LIBRARY ")]
    if not (any("libinfiniops" in name for name in libraries)):
        raise AssertionError()
    if not (any("libinfinirt" in name for name in libraries)):
        raise AssertionError()
    return {
        "success": success,
        "graph": graph,
        "data": observations,
        "libraries": libraries,
    }


def compare(left, right):
    a, b = read_log(left), read_log(right)
    if not (a["success"]["mode"] == b["success"]["mode"] == "legacy"):
        raise AssertionError()
    for name in ["capture", "invocation"]:
        if not (a["success"][name] == b["success"][name]):
            raise AssertionError()
    if not (a["data"] == b["data"]):
        raise AssertionError("old/new legacy raw float bits differ")
    return {
        "status": "BITWISE_EQUAL",
        "observations": 15,
        "float_values": 720,
        "capture": a["success"]["capture"],
        "invocation": a["success"]["invocation"],
        "left_sha256": hashlib.sha256(Path(left).read_bytes()).hexdigest(),
        "right_sha256": hashlib.sha256(Path(right).read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.left, args.right), indent=2))
