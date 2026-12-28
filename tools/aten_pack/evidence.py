"""Replayable qualification evidence for trusted, isolated test hosts.

A summary never substitutes for the source transcripts. A shared archive keeps
a single copy per client when many candidate packages share the same SDK.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile


def canonical(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))


def retain(lines, archive):
    # Normalize only line endings so iterators, file handles and splitlines()
    # give identical evidence. Preserve warning order and all unrelated rows.
    text = "".join(line.rstrip("\r\n") + "\n" for line in lines)
    content = text.encode()
    sha = hashlib.sha256(content).hexdigest()
    if archive is None:
        return sha, {"text": text}
    root = Path(archive)
    root.mkdir(parents=True, exist_ok=True)
    target = root / (sha + ".log")
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as temp:
            temp.write(content)
        os.replace(temp.name, target)
    elif target.read_bytes() != content:
        raise ValueError("changed archived transcript")
    return sha, {"archive": str(root.resolve())}


def load_logs(evidence):
    """Verify each transcript before replay. The caller has validated run digests."""
    refs = evidence.get("transcripts")
    if not isinstance(refs, list) or len(refs) != len(evidence["runs"]):
        raise ValueError("missing qualification transcripts")
    logs = []
    for ref, run in zip(refs, evidence["runs"]):
        sha = run["transcript"]
        if not isinstance(ref, dict):
            raise ValueError("invalid transcript reference")
        if set(ref) == {"text"} and isinstance(ref["text"], str):
            content = ref["text"].encode()
        elif set(ref) == {"archive"} and isinstance(ref["archive"], str):
            try:
                content = (Path(ref["archive"]) / (sha + ".log")).read_bytes()
            except OSError as error:
                raise ValueError("missing archived transcript") from error
        else:
            raise ValueError("ambiguous transcript reference")
        if hashlib.sha256(content).hexdigest() != sha:
            raise ValueError("qualification transcript mismatch")
        logs.append(content.decode().splitlines(keepends=True))
    return logs
