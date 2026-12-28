"""Compose a qualified functional base and a qualified extension for one SDK."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

from .qualify import checksum


def compose(base, supplement, destination, *, trial=False):
    if destination.exists():
        raise FileExistsError(destination)
    manifests = []
    for package in (base, supplement):
        data = json.loads((package / "manifest.json").read_text())
        if not trial and not (data.get("tested_library") and data.get("tested_package")):
            raise ValueError("only qualified inputs may be composed")
        manifests.append(data)
    left, right = manifests
    for key in ("device", "torch"):
        if not left.get(key) or left[key] != right.get(key):
            raise ValueError("inconsistent " + key)
    if set(left["generated"]) & set(right["generated"]):
        raise ValueError("duplicate contract across inputs")
    if any(not schema.startswith("aten::") for m in manifests for schema in m["generated"].values()):
        raise ValueError("only ATen schemas may be composed")
    for name in ("boxed.h", "vjp.h", "include/aten_pack/dense.h", "provider-package.cmake"):
        if (base / name).read_bytes() != (supplement / name).read_bytes():
            raise ValueError("inconsistent package support: " + name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        output = Path(temp) / "pack"
        shutil.copytree(supplement, output)
        routes = {}
        for package in (base, supplement):
            routes.update(json.loads((package / "out_routes.json").read_text()))
        (output / "out_routes.json").write_text(json.dumps(routes, sort_keys=True) + "\n")
        for name in left["generated"]:
            for rel in ("contracts/functional/{}.json", "suites/functional/{}.json",
                        "include/aten_pack/{}.h"):
                path = rel.format(name)
                shutil.copyfile(base / path, output / path)
        def groups(package):
            return {line for f in (package / "providers").glob("*.cc")
                    for line in f.read_text().splitlines() if line.startswith("INFINIOPS_IMPLEMENTATION(")}
        if groups(base) & groups(supplement):
            raise ValueError("overlapping provider groups; compose packages generated with distinct modes")
        for file in (base / "providers").glob("*.cc"):
            shutil.copyfile(file, output / "providers" / ("base_" + file.name))
        active = {**left["generated"], **right["generated"]}
        gaps = {**left["unavailable"], **right["unavailable"]}
        merged = dict(trial=trial, device=left["device"], torch=left["torch"], generated=active,
                      unavailable={k: v for k, v in gaps.items() if k not in active},
                      vjp=left["vjp"] + right["vjp"], precision={**left.get("precision", {}), **right.get("precision", {})},
                      inputs=[dict(sha256=checksum(root), tested_library=m.get("tested_library"),
                                   reference=m.get("reference"), inputs=m.get("inputs"))
                              for root, m in zip((base, supplement), manifests)])
        (output / "manifest.json").write_text(json.dumps(merged, sort_keys=True) + "\n")
        output.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("base", "supplement", "destination"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--trial", action="store_true", help="allow unqualified packages for integrated tests")
    args = parser.parse_args()
    compose(args.base, args.supplement, args.destination, trial=args.trial)
