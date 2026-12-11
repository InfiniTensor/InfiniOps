#!/usr/bin/env python3
"""Stage a public model from a mirror using a frozen publisher file manifest."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.parse import quote, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conformance.sources import _no_symlink, _safe_relative, manifest_digest, sha256_file


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save(path, value):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    staged.replace(path)


def verify(path, entry):
    require(path.stat().st_size == entry["bytes"], f"Wrong byte count: {path}")
    sha256 = hashlib.sha256()
    if "publisher_blob_sha1" in entry:
        git = hashlib.sha1(b"blob " + str(entry["bytes"]).encode() + b"\0")
    else:
        git = None
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            sha256.update(chunk)
            if git is not None:
                git.update(chunk)
    require(sha256.hexdigest() == entry["sha256"], f"Mirror SHA-256 differs: {path}")
    if git is not None:
        require(git.hexdigest() == entry["publisher_blob_sha1"], f"Publisher Git blob differs: {path}")
    return sha256.hexdigest()


def validate_snapshot(index, revision):
    require(
        isinstance(index, dict) and index.get("publisher_revision") == revision
        and re.fullmatch(r"[0-9a-f]{40}", revision),
        "Expected a publisher commit pinned by the caller",
    )
    files = index["files"]
    require(isinstance(files, dict) and files, "Empty snapshot")
    for name, entry in files.items():
        require(len(_safe_relative(name).parts) == 1, "Nested model files are not supported")
        if "staged_publisher_url" in entry:
            expected = f"https://huggingface.co/{index['model_id']}/resolve/{revision}/{quote(name)}"
            require(entry["staged_publisher_url"] == expected and "mirror_url" not in entry
                    and "publisher_blob_sha1" in entry, f"Invalid staged publisher source: {name}")
        else:
            uri = urlsplit(entry["mirror_url"])
            require(uri.scheme == "https" and uri.hostname == index["mirror_hostname"]
                    and not uri.username and not uri.password, f"Unexpected mirror origin: {name}")
        require(type(entry["bytes"]) is int and entry["bytes"] > 0
                and re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]), f"Invalid size or digest: {name}")
        if "publisher_blob_sha1" in entry:
            require(re.fullmatch(r"[0-9a-f]{40}", entry["publisher_blob_sha1"]),
                    f"Invalid publisher Git blob: {name}")
    require({"config.json", "tokenizer.json"} <= files.keys() and {"LICENSE", "README.md"} & files.keys(),
            "Incomplete published model metadata")
    weights = {name for name in files if name.endswith(".safetensors")}
    require(weights and ("model.safetensors.index.json" in files or weights == {"model.safetensors"}),
            "Expected an index for a sharded checkpoint or one unsharded model.safetensors")
    return files


def tensor_count(model, names):
    weights = {name for name in names if name.endswith(".safetensors")}
    index = model / "model.safetensors.index.json"
    if index.name in names:
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        require(set(weight_map.values()) == weights, "Checkpoint index and verified shards differ")
        return len(weight_map)
    with (model / "model.safetensors").open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        require(0 < size <= 100_000_000, "Invalid safetensors header size")
        header = stream.read(size)
    require(len(header) == size, "Truncated safetensors header")
    fields = json.loads(header)
    require(isinstance(fields, dict), "Invalid safetensors header")
    fields.pop("__metadata__", None)
    require(fields, "Empty safetensors header")
    return len(fields)


def download(curl, name, entry, part, log):
    for attempt in range(3):
        offset = part.stat().st_size if part.exists() else 0
        require(offset <= entry["bytes"], f"Part exceeds expected size: {name}")
        if offset == entry["bytes"]:
            return
        with log.open("a", encoding="utf-8") as output:
            output.write(f"attempt={attempt + 1} file={name} offset={offset}\n")
            output.flush()
            command = [curl, "--fail", "--location", "--silent", "--show-error",
                       "--proto", "=https", "--proto-redir", "=https", "--connect-timeout", "20",
                       "--speed-limit", "8192", "--speed-time", "120", "--max-time", "7200",
                       "--continue-at", "-", "--output", str(part), entry["mirror_url"]]
            proc = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=output, stderr=output)
            output.write(f"exit={proc.returncode}\n")
        if proc.returncode == 0:
            require(part.is_file() and part.stat().st_size == entry["bytes"],
                    f"Incomplete mirror response: {name}")
            return
    raise OSError(f"Mirror download failed: {name}; see {log}")


def acquire(index_path, output, revision, curl):
    import fcntl

    output = _no_symlink(output)
    output.mkdir(parents=True, exist_ok=True)
    with _no_symlink(output / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        index_path = _no_symlink(index_path)
        index_hash = sha256_file(index_path)
        index = json.loads(index_path.read_text(encoding="utf-8"))
        files = validate_snapshot(index, revision)
        model, partial = output / "model", output / "partial"
        _no_symlink(model).mkdir(exist_ok=True)
        _no_symlink(partial).mkdir(exist_ok=True)
        status = output / "status.json"
        if status.exists():
            previous = json.loads(status.read_text(encoding="utf-8"))
            require(previous["index_sha256"] == index_hash, "Existing acquisition belongs to another manifest")
        require({p.name for p in model.iterdir()} <= files.keys(), "Unexpected model files")
        ordered = sorted(files, key=lambda name: (name.endswith(".safetensors"), name))
        state = {"status": "FETCHING", "model": index["model_id"], "revision": revision,
                 "index_sha256": index_hash, "files_verified": {}, "total_bytes": sum(x["bytes"] for x in files.values())}
        save(status, state)
        try:
            remaining = 0
            for name, entry in files.items():
                target, part = _no_symlink(model / name), _no_symlink(partial / name)
                if target.exists():
                    continue
                remaining += entry["bytes"] - (part.stat().st_size if part.is_file() else 0)
            require(shutil.disk_usage(output).free >= remaining, "Insufficient space to finish the frozen snapshot")
            for name in ordered:
                target, part = _no_symlink(model / name), _no_symlink(partial / name)
                state["active_file"] = name
                save(status, state)
                entry = files[name]
                if target.exists():
                    digest = verify(target, entry)
                else:
                    require("staged_publisher_url" not in entry, f"Stage the exact publisher file: {name}")
                    download(curl, name, entry, part, output / "download.log")
                    digest = verify(part, entry)
                    part.replace(target)
                state["files_verified"][name] = digest
                save(status, state)
            weights = {n for n in files if n.endswith(".safetensors")}
            record = {
                "model_id": index["model_id"], "publisher_revision": revision, "model_root": str(model),
                "index_sha256": index_hash, "files": state["files_verified"],
                "manifest_sha256": manifest_digest(state["files_verified"]),
                "weight_shards": len(weights), "tensor_count": tensor_count(model, files),
            }
            save(output / "model.lock.json", record)
            state.update(status="MODEL_SNAPSHOT_VERIFIED", model_lock_sha256=sha256_file(output / "model.lock.json"))
            state.pop("active_file", None)
        except Exception as error:
            state.update(status="FAILED", error=repr(error))
            raise
        finally:
            save(status, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--publisher-revision", required=True)
    parser.add_argument("--curl", default="/usr/bin/curl")
    args = parser.parse_args()
    acquire(args.index, args.output, args.publisher_revision, args.curl)


if __name__ == "__main__":
    main()
