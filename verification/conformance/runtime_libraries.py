"""Verify a process's observed shared-library paths against frozen vendor inputs."""

import json
from pathlib import Path
import re

from .sources import sha256_file


def read_runtime_lock(data):
    lock = json.loads(data)
    if not isinstance(lock, dict) or not lock:
        raise ValueError("Runtime lock requires at least one named library")
    for name, entry in lock.items():
        if (not re.fullmatch(r"[A-Za-z0-9_.+-]+\.so", name) or not isinstance(entry, dict)
                or set(entry) != {"path", "sha256"} or not isinstance(entry["path"], str)
                or not Path(entry["path"]).is_absolute() or not isinstance(entry["sha256"], str)
                or not re.fullmatch(r"[a-f0-9]{64}", entry["sha256"])):
            raise ValueError(f"Invalid runtime lock entry: {name}")
    return lock


def mapped_runtime_paths():
    paths = set()
    for line in Path("/proc/self/maps").read_text(encoding="utf-8").splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5].startswith("/"):
            paths.add(fields[5])
    return paths


def verify_runtime_paths(paths, lock, *, allow_unloaded=False):
    """Require one backing path and the expected bytes per loaded library family."""
    filenames = {path: Path(path.removesuffix(" (deleted)")).name for path in paths}
    observed = {}
    for name, entry in lock.items():
        matches = {path for path, filename in filenames.items()
                   if filename == name or filename.startswith(name + ".")}
        if not matches and allow_unloaded:
            continue
        if len(matches) != 1:
            raise ValueError(f"Expected one mapped vendor library for {name}, observed {sorted(matches)}")
        (mapped,) = matches
        expected = Path(entry["path"]).resolve(strict=True)
        if mapped.endswith(" (deleted)") or Path(mapped) != expected:
            raise ValueError(f"Mapped vendor library for {name} differs from the frozen path: {mapped}")
        if sha256_file(expected) != entry["sha256"]:
            raise ValueError(f"Mapped vendor library for {name} differs from the frozen SHA-256")
        observed[name] = {"path": str(expected), "sha256": entry["sha256"]}
    return observed
