"""Run invalid native calls in a fresh process, never fork a CUDA context."""

import os
import re
import signal
import subprocess
import sys


def check_in_child(request, pattern):
    node = request.node.nodeid
    if os.environ.get("INFINI_CONTRACT_TEST") == node:
        import resource

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        return True
    args = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-qs", node]
    devices = request.config.getoption("--devices")
    if devices:
        args.extend(["--devices", *devices])
    result = subprocess.run(
        args,
        cwd=request.config.rootpath,
        env={**os.environ, "INFINI_CONTRACT_TEST": node, "PYTEST_ADDOPTS": ""},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == -signal.SIGABRT, result.stdout + result.stderr
    assert re.search(pattern, result.stderr), result.stderr
    return False
