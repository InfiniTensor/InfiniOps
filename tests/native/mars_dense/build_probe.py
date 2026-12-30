"""Use the same compiler and headers as the configured InfiniOps Ninja build."""

import os
import shlex
import subprocess
import sys
from pathlib import Path

build = Path(sys.argv[1]).resolve()
hpcc = Path(os.environ["HPCC_PATH"])
sdk = Path(os.environ["INFINI_ROOT"])
source = Path(__file__).resolve().with_name("probe.cu")
commands = subprocess.check_output(["ninja", "-t", "commands"], cwd=build, text=True)
command = next(
    line
    for line in commands.splitlines()
    if line.endswith("/mars/ops/flash_attn_varlen_func/kernel.cu")
)
args = shlex.split(command)
subprocess.run(
    [*args[: args.index("-MD")], "-c", source, "-o", "dense_probe.o"],
    cwd=build,
    check=True,
)
subprocess.run(
    [
        "htcc",
        "-shared",
        "dense_probe.o",
        "-o",
        "dense_probe.so",
        f"-L{hpcc}/lib",
        "-lhctlassEx",
        "-lhcruntime",
        "-lruntime_cu",
        f"-L{sdk}/lib",
        "-linfinirt",
    ],
    cwd=build,
    check=True,
)
