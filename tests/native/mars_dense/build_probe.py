"""Use the same compiler and headers as the configured InfiniOps Ninja build."""

import os
import shlex
import subprocess
import sys
from pathlib import Path

build = Path(sys.argv[1]).resolve()
hpcc = Path(os.environ["HPCC_PATH"])
sdk = Path(os.environ["INFINI_ROOT"])
source = Path(__file__).resolve().parent
commands = subprocess.check_output(["ninja", "-t", "commands"], cwd=build, text=True)
command = next(
    line
    for line in commands.splitlines()
    if line.endswith("/mars/ops/flash_attn_varlen_func/kernel.cu")
)
args = shlex.split(command)
for filename, name in (
    ("probe.cu", "dense_probe"),
    ("blocked_probe.cu", "blocked_probe"),
    ("cache_probe.cu", "cache_probe"),
):
    subprocess.run(
        [*args[: args.index("-MD")], "-c", source / filename, "-o", f"{name}.o"],
        cwd=build,
        check=True,
    )
    subprocess.run(
        [
            "htcc",
            "-shared",
            f"{name}.o",
            "-o",
            f"{name}.so",
            f"-L{hpcc}/lib",
            "-lhctlassEx",
            "-lhcblas",
            "-lhcruntime",
            "-lruntime_cu",
            f"-L{sdk}/lib",
            "-linfinirt",
        ],
        cwd=build,
        check=True,
    )
