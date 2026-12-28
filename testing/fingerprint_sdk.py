"""Fingerprint the linked SDK and verify mapped images in a Linux test host."""
import hashlib
import json
import mmap
import re
from pathlib import Path
import sys


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def linked_inputs(path):
    marker = b"InfiniOpsInputsV1:"
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as image:
        offset = image.find(marker)
        if offset < 0 or image.find(marker, offset + 1) >= 0:
            raise ValueError("missing or ambiguous InfiniOps package identity")
        start = offset + len(marker)
        return json.loads(image[start:image.find(b"\0", start)])


def _mappings(path):
    rows = {}
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(None, 5)
        if len(fields) != 6 or Path(fields[5].split(" (deleted)", 1)[0]).name != path.name:
            continue
        rows[fields[0]] = (fields[1], (fields[5], fields[3], int(fields[4])))
    return rows


def mapped(path):
    """Compare two kernel mapping identities in the same filesystem namespace.

    In overlay containers stat() can report the overlay device whereas maps
    reports the backing filesystem. Compare the loaded executable with an
    independent, read-only mapping of the exact file being hashed.
    """
    before = _mappings(path)
    identities = {key for _, key in before.values()}
    if len(identities) != 1 or not any("x" in perm for perm, _ in before.values()):
        raise ValueError(f"missing or ambiguous executable mapping for {path.name}")
    name, _, inode = next(iter(identities))
    if name != str(path) or not inode:
        raise ValueError(f"unexpected loaded artifact for {path.name}")
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as image:
        after = _mappings(path)
        added = after.keys() - before.keys()
        if (len(added) != 1 or any(after.get(k) != v for k, v in before.items()) or
                after[next(iter(added))][1] not in identities):
            raise ValueError(f"file differs from loaded image for {path.name}")
        return hashlib.sha256(image).hexdigest()


def runtime_image():
    """Locate the one live InfiniRT executable, including a versioned SONAME."""
    images = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(None, 5)
        if len(fields) != 6 or "x" not in fields[1]:
            continue
        name = fields[5].removesuffix(" (deleted)")
        if re.fullmatch(r"libinfinirt\.so(?:\.\d+)*", Path(name).name):
            images.add(Path(name))
    if len(images) != 1:
        raise ValueError("missing or ambiguous InfiniRT executable mapping")
    return mapped(images.pop())


def verify_loaded(library, runner, device, torch):
    """Call inside the host after loading the SDK and runner, before invocation."""
    library, runner = Path(library).resolve(), Path(runner).resolve()
    data = dict(device=device, torch=str(torch), library=mapped(library), runner=mapped(runner),
                inputs=linked_inputs(library), runtime=runtime_image())
    if data["runtime"] != data["inputs"].get("runtime"):
        raise ValueError("loaded InfiniRT differs from pinned runtime")
    print("INFINIOPS_VERIFIED " + json.dumps(data, sort_keys=True), flush=True)


if __name__ == "__main__":
    library, output, runner = map(Path, sys.argv[1:])
    output.write_text(json.dumps(dict(path=str(library.resolve()), sha256=digest(library),
                                      runner_sha256=digest(runner)), sort_keys=True))
