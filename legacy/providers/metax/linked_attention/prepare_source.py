"""Verify fixed origins and materialize declaration/view support only."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory


ROUTES = ("flash_attn_varlen_func", "flash_attn_with_kvcache")
SHARED = ("torch/c10.h", "torch/device_.h", "torch/tensor_.h", "torch/metax/c10.h")
REVISION = "1ca4777610d77e9063fffdb975ab35da8466104d"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--lock", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--print-dependencies", action="store_true")
    args = parser.parse_args()
    project = json.loads(args.lock.read_text(encoding="utf-8"))["projects"]["InfiniOps"]
    if project["revision"] != REVISION:
        raise ValueError("MetaX linked provider requires the frozen InfiniOps revision")
    sources = list(SHARED)
    for operator in ROUTES:
        sources.append(f"linked/torch/ops/{operator}.h")
        sources.extend(f"linked/torch/metax/ops/{operator}/flash_attn.{suffix}"
                       for suffix in ("h", "cc"))
    content = {}
    reference_only = {}
    for name in sources:
        path = args.source / "src" / name
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != project["files"].get("src/" + name):
            raise ValueError(f"Fixed MetaX linked source differs: {name}")
        if name in SHARED or name.endswith("/flash_attn.h"):
            content[name] = data
        else:
            reference_only[name] = hashlib.sha256(data).hexdigest()
    if args.output.exists():
        entries = list(args.output.rglob("*"))
        if args.output.is_symlink() or any(path.is_symlink() for path in entries):
            raise ValueError("Linked MetaX view output")
        present = {path.relative_to(args.output).as_posix()
                   for path in entries if path.is_file()}
        if not present <= set(content) | {"source-audit.json"}:
            raise ValueError("Unexpected MetaX view output; use a clean declaration-only directory")
    for name, data in content.items():
        expected = data
        target = args.output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            previous = target.read_bytes()
            if previous == expected:
                continue
            if previous != data:
                raise ValueError(f"Generated MetaX linked source differs: {target}")
        with TemporaryDirectory(dir=target.parent) as staging:
            temporary = Path(staging) / target.name
            temporary.write_bytes(expected)
            temporary.replace(target)
    audit = {
        "fixed_revision": REVISION,
        "compiled_support": {name: hashlib.sha256(data).hexdigest()
                             for name, data in content.items()},
        "reference_only": reference_only,
        "old_vendor_translation_units_compiled": False,
        "old_generic_execution_headers_compiled": False,
    }
    audit_path = args.output / "source-audit.json"
    audit_bytes = (json.dumps(audit, sort_keys=True, indent=2) + "\n").encode()
    if audit_path.exists() and audit_path.read_bytes() != audit_bytes:
        raise ValueError("Generated MetaX linked source audit differs")
    if not audit_path.exists():
        with audit_path.open("xb") as stream:
            stream.write(audit_bytes)
    if args.print_dependencies:
        for name in sources:
            print((args.source / "src" / name).absolute().as_posix())


if __name__ == "__main__":
    main()
