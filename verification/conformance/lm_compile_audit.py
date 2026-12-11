"""Audit fixed LM TU coverage, including exact intra-build dependency repeats.

A dependency command repeated by Xmake is admissible only when its complete
argv matches a runtime command already freshly compiled in this invocation.
Unknown units, changed flags/SDKs, stale initial hits and remote hits fail.
"""

from __future__ import annotations

import re
import shlex

TARGETS = {"infinilm_runtime": 12, "_infinilm": 127}
COUNTERS = (
    "cache hit",
    "cache miss",
    "new cached files",
    "remote cache hit",
    "compile fallback count",
    "preprocess failed",
)


def require(value, message):
    if not value:
        raise ValueError(message)


def compile_rows(text):
    return [
        shlex.split(line)
        for line in text.splitlines()
        if line.startswith("/usr/bin/g++ -c ")
    ]


def compile_counters(text):
    values = {}
    for name in COUNTERS:
        rows = re.findall(r"^" + re.escape(name) + r": (\d+)\s*$", text, re.M)
        require(len(rows) == 1, "missing or duplicate compilation counter: " + name)
        values[name] = int(rows[0])
    return values


def audit(logs, reference_logs, sdk_prefix):
    units, stats, runtime_commands, repeats = {}, {}, {}, []
    for target, count in TARGETS.items():
        reference = compile_rows(reference_logs[target])
        require(
            len(reference) == len({r[-1] for r in reference}) == count,
            "reference TU inventory differs: " + target,
        )
        own = []
        target_repeats = []
        rows = compile_rows(logs[target])
        for argv in rows:
            require(
                all(
                    flag in argv
                    for flag in ("-O3", "-std=c++17", "-D_GLIBCXX_USE_CXX11_ABI=0")
                ),
                "required fixed compile flags missing",
            )
            require("-I" + sdk_prefix + "/include" in argv, "TU uses wrong SDK")
            require(
                [
                    a
                    for a in argv
                    if a.startswith("-I")
                    and (
                        a == "-I" + sdk_prefix + "/include"
                        or a.endswith("/sdk/include")
                    )
                ]
                == ["-I" + sdk_prefix + "/include"],
                "multiple SDK include prefixes",
            )
            require(argv.count("-o") == 1, "missing or duplicate object path")
            source, obj = argv[-1], argv[argv.index("-o") + 1]
            require(
                source.startswith("csrc/") and source.endswith((".cc", ".cpp", ".cxx")),
                "unknown TU path",
            )
            if target == "_infinilm" and source in runtime_commands:
                require(
                    argv == runtime_commands[source],
                    "dependency repeat changed compile argv",
                )
                require(
                    "/infinilm_runtime/" in obj,
                    "dependency repeat uses different object",
                )
                target_repeats.append(argv)
            else:
                require("/" + target + "/" in obj, "TU belongs to another target")
                own.append(source)
                if target == "infinilm_runtime":
                    require(
                        source not in runtime_commands, "duplicate initial runtime TU"
                    )
                    runtime_commands[source] = argv
        require(
            len(own) == len(set(own)) == count, "own TU coverage differs: " + target
        )
        require(set(own) == {r[-1] for r in reference}, "source set differs: " + target)
        observed = compile_counters(logs[target])
        require(
            observed
            == {
                "cache hit": len(target_repeats),
                "cache miss": count,
                "new cached files": count,
                "remote cache hit": 0,
                "compile fallback count": 0,
                "preprocess failed": 0,
            },
            "fresh compilation/repeat counters differ: " + target,
        )
        units[target], stats[target] = own, observed
        repeats.extend(target_repeats)
    return {
        "compile_units": units,
        "cache_stats": stats,
        "identical_intra_build_runtime_repeats": repeats,
        "fresh_compilation_misses": sum(s["cache miss"] for s in stats.values()),
    }
