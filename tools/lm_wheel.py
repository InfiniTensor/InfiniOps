"""Validate the native payload shared by the pinned LM build and qualification tools."""
import hashlib
import re
from pathlib import PurePosixPath


REQUIRED_DEPS = ("libinfinirt.so", "libinfiniccl.so")
OPTIONAL_LIBS = ("sampling.so", "libtvm_ffi.so")
PACKAGED_DEPS = REQUIRED_DEPS + OPTIONAL_LIBS
RUNTIME = "libinfinilm_runtime.so"


def check_payload(archive, sdk_files):
    """Return the extension and native SHA-256s. Only packaged SDK libraries belong here."""
    names = archive.namelist()
    if len(names) != len(set(names)):
        raise ValueError("Wheel contains duplicate entries")
    for name in names:
        if "\\" in name or ":" in name or any(
                part in ("", ".", "..") for part in name.removesuffix("/").split("/")):
            raise ValueError(f"Invalid wheel member: {name}")
    roots = [n for n in names if re.fullmatch(r"_infinilm\.[^/]+\.so", n)]
    if len(roots) != 1:
        raise ValueError("Expected one root _infinilm extension")
    for notice in ("LICENSE", "THIRD_PARTY.txt"):
        path = "infinilm/licenses/InfiniOps/" + notice
        if path not in names or not archive.getinfo(path).file_size:
            raise ValueError(f"Missing wheel notice: {path}")

    expected = {name: sdk_files["lib/" + name] for name in ("libinfiniops.so", *REQUIRED_DEPS)}
    for name in OPTIONAL_LIBS:
        if "lib/" + name in sdk_files:
            expected[name] = sdk_files["lib/" + name]
    paths = {"infinilm/_lib/" + n for n in (*expected, RUNTIME)}
    for name in names:
        leaf = PurePosixPath(name).name
        if leaf in ("libinfiniops.so", *PACKAGED_DEPS, RUNTIME) and name not in paths:
            raise ValueError(f"Unexpected or misplaced runtime: {name}")
    missing = paths.difference(names)
    if missing:
        raise ValueError(f"Missing wheel libraries: {sorted(missing)}")

    native = {}
    for name in names:
        if not name.endswith(".so"):
            continue
        with archive.open(name) as stream:
            first = stream.read(4)
            if name == roots[0] and first != b"\x7fELF":
                raise ValueError("Invalid _infinilm extension")
            if not first:
                raise ValueError(f"Empty native member: {name}")
            h = hashlib.sha256(first)
            for block in iter(lambda: stream.read(1048576), b""):
                h.update(block)
        native[name] = h.hexdigest()
    for name, digest in expected.items():
        if native["infinilm/_lib/" + name] != digest:
            raise ValueError(f"Wheel SDK runtime differs from consumed installation: {name}")
    return roots[0], native
