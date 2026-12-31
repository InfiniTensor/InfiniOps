"""Embed reproducible source-package identities in the linked InfiniOps image."""
import argparse
import hashlib
import json
from pathlib import Path


def checksum(root, *, manifest_bytes=None):
    """Bind an observation to all generated sources, rules, suites and mappings."""
    digest = hashlib.sha256()
    for child in sorted(path for path in root.rglob("*") if path.is_file()):
        digest.update(child.relative_to(root).as_posix().encode() + b"\0")
        data = manifest_bytes if manifest_bytes is not None and child == root / "manifest.json" else child.read_bytes()
        digest.update(hashlib.sha256(data).digest())
    return digest.hexdigest()


def receipt(roots, providers, options, runtime):
    return dict(packages=sorted(checksum(path) for path in roots),
                providers=hashlib.sha256(providers.read_bytes()).hexdigest(),
                options=options, runtime=runtime)


def embed(output, data):
    # A read-only image marker avoids a public ABI symbol, a writable sidecar
    # read at run time, or a per-operator lookup. Never embed local paths.
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"))
    source = '''// Generated aggregate of the selected provider package inputs.
#if defined(__has_attribute)
# if __has_attribute(retain)
__attribute__((retain))
# endif
#endif
#if defined(__GNUC__) || defined(__clang__)
__attribute__((used))
#endif
static const char infiniops_inputs[] = ''' + json.dumps('InfiniOpsInputsV1:' + payload) + ''';
'''
    if not output.exists() or output.read_text() != source:
        output.write_text(source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("providers", type=Path)
    parser.add_argument("options")
    parser.add_argument("runtime")
    parser.add_argument("roots", type=Path, nargs="+")
    args = parser.parse_args()
    embed(args.output, receipt(args.roots, args.providers, args.options, args.runtime))
