"""Resolve a package's reviewed contract mappings against a target SDK at configure time."""
import argparse
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import assemble_providers


def load_adapter(path):
    spec = importlib.util.spec_from_file_location("provider_adapter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    keys = list(module.catalog())
    if not callable(module.generate) or not keys or len(set(keys)) != len(keys):
        raise ValueError(f"empty or duplicate provider catalog in {path}")
    for key in keys:
        if not re.fullmatch(r"[a-z][a-z0-9_]*/[a-z][a-z0-9_]*", key):
            raise ValueError(f"invalid provider contract path: {key}")
    return module, set(keys)


class Generation:
    """Adapters declare every mapping as emitted or unavailable, with a reason."""

    def __init__(self, root, sdk, contracts, device, keys, only=(), exclude=()):
        self.root, self.sdk, self.contracts = root, sdk, contracts
        self.device, self.metadata = device, {}
        self.dependencies, self.files, self.skipped = set(), {}, {}
        self.keys, self.required = set(keys), set(only)
        self.enabled = (self.required or self.keys) - set(exclude)
        unknown = (self.required | set(exclude)) - self.keys
        if unknown or self.required & set(exclude):
            raise ValueError(f"unknown or conflicting selections: {sorted(unknown | (self.required & set(exclude)))}")
        for key in sorted(self.keys):
            self.watch(self.contracts / (key + ".json"))
            if key not in self.enabled:
                self.skipped[key] = "excluded by build selection"

    def watch(self, path):
        path = Path(path).absolute()
        if not path.exists():
            raise ValueError(f"missing generation input: {path}")
        self.dependencies.add(path)

    def selected(self, key):
        if key not in self.keys:
            raise ValueError(f"undeclared provider contract: {key}")
        return key in self.enabled

    def skip(self, key, reason):
        if not self.selected(key) or key in self.skipped or not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"invalid skip: {key}")
        self.skipped[key] = str(reason)

    def emit(self, name, text, contracts):
        keys = list(contracts)
        if (not re.fullmatch(r"[a-zA-Z0-9_]+\.(?:cc|cu)", name) or name in self.files
                or not text.strip() or not keys or len(keys) != len(set(keys))
                or not set(keys) <= self.enabled):
            raise ValueError(f"invalid generated source or mappings: {name} {keys}")
        self.files[name] = text, sorted(keys)

    def validate(self):
        seen = set(self.skipped)
        for name, (_, keys) in self.files.items():
            if seen.intersection(keys):
                raise ValueError(f"duplicate mapping in {name}: {sorted(seen.intersection(keys))}")
            seen.update(keys)
        if seen != self.keys:
            raise ValueError(f"missing provider decisions: {sorted(self.keys - seen)}")
        if self.required & self.skipped.keys():
            raise ValueError(f"requested provider unavailable: {self.skipped}")


def publish(ctx, output, adapter):
    ctx.validate()
    output.mkdir(parents=True, exist_ok=True)
    entries = []
    anchors = set()
    for name, (text, keys) in sorted(ctx.files.items()):
        source = output / name
        anchor = assemble_providers.parse_anchor(source, text)
        if not anchor or anchor[1] != "_SET":
            raise ValueError(f"{name}: generated units require a typed GROUP registration")
        if anchor[0] in anchors:
            raise ValueError(f"{name}: duplicate registration anchor {anchor[0]}")
        anchors.add(anchor[0])
        entries.append(dict(source=name, contracts=keys, sha256=hashlib.sha256(text.encode()).hexdigest()))
    manifest = dict(format=1, device=ctx.device, metadata=ctx.metadata, generated=entries,
                    skipped=ctx.skipped, adapter_sha256=hashlib.sha256(adapter.read_bytes()).hexdigest())
    encoded = json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    for name, (text, _) in sorted(ctx.files.items()):
        assemble_providers.write_changed(output / name, text)
    # Only retire units previously published by this generator.
    previous = output / "sources.txt"
    if previous.is_file():
        for name in set(previous.read_text().splitlines()) - ctx.files.keys():
            if re.fullmatch(r"[a-zA-Z0-9_]+[.](?:cc|cu)", name):
                (output / name).unlink(missing_ok=True)

    def write(name, lines):
        assemble_providers.write_changed(output / name, "".join(f"{s}\n" for s in sorted(lines)))
    write("sources.txt", ctx.files)
    write("contracts.txt", ctx.keys - ctx.skipped.keys())
    write("dependencies.txt", ctx.dependencies)
    assemble_providers.write_changed(output / "manifest.json", encoded)
    print(f"{adapter.parent.name} on {ctx.device}: {len(ctx.keys)-len(ctx.skipped)} mappings, "
          f"{len(ctx.skipped)} skipped (see {output / 'manifest.json'})")


def main():
    parser = argparse.ArgumentParser()
    for opt in ("contracts", "sdk", "adapter", "output"):
        parser.add_argument("--" + opt, type=Path, required=True)
    parser.add_argument("--device", required=True)
    for opt in ("only", "exclude"):
        parser.add_argument("--" + opt, action="append", default=[])
    parser.add_argument("--capabilities", type=Path)
    a = parser.parse_args()
    module, keys = load_adapter(a.adapter)
    ctx = Generation(a.adapter.parent, a.sdk, a.contracts, a.device, keys, a.only, a.exclude)
    if a.capabilities:
        ctx.watch(a.capabilities)
        module.load_capabilities(ctx, a.capabilities)
    module.generate(ctx)
    publish(ctx, a.output, a.adapter)


if __name__ == "__main__":
    main()
