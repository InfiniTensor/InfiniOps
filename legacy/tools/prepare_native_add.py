#!/usr/bin/env python3
"""Derive the reviewed private Add execution adapter from hash-locked inputs.

The old sources and kernel bodies are never edited. This intentionally handles
one pinned Add implementation, not arbitrary operators or unreviewed providers.
"""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

REVISION = "1ca4777610d77e9063fffdb975ab35da8466104d"
FULL_HASH = "9f832035dced3f7c43c8b0ea76baec3e39c1a337a3364d39444eeb18931b37bf"
OWNED = {
    "lm_add_cpu.h",
    "lm_add_cuda.h",
    "lm_add_nvidia.h",
    "add-execution-audit.json",
    ".generated-files.json",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON field: {key}")
            result[key] = value
        return result

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def safe_file(root, relative):
    path = Path(relative)
    if (
        not relative
        or "\\" in relative
        or ":" in relative
        or path.is_absolute()
        or ".." in path.parts
        or path.as_posix() != relative
    ):
        raise ValueError("Invalid Add recipe input path")
    target = root
    for part in path.parts:
        target /= part
        if target.is_symlink():
            raise ValueError("Add adapter inputs must not contain symlinks")
    return target


def replace(text, before, after, changes, label, count=1):
    actual = text.count(before)
    if actual != count:
        raise ValueError(
            f"{label}: expected {count} transformation matches, got {actual}"
        )
    changes.append({"label": label, "count": count, "before": before, "after": after})
    return text.replace(before, after)


def body(text, signature):
    start = text.index("{", text.index(signature))
    depth, end = 1, start + 1
    while depth:
        depth += (text[end] == "{") - (text[end] == "}")
        end += 1
    return text[start:end]


def derive(kind, raw):
    original = raw.decode("utf-8").replace("\r\n", "\n")
    text, changes = original, []
    if kind == "nvidia":
        edits = [
            (
                "INFINI_OPS_NVIDIA_ADD_KERNEL_H_",
                "INFINI_OPS_PRIVATE_LM_ADD_NVIDIA_H_",
                "private guard",
                2,
            ),
            (
                '"native/cuda/ops/add/kernel.h"',
                '"lm_add_cuda.h"',
                "derived parent include",
                1,
            ),
            (
                "template <>\nclass Operator<Add, Device::Type::kNvidia>",
                "class INFINIOPS_INTERNAL LmAddNvidiaAdapter",
                "private concrete type",
                1,
            ),
            (
                "CudaAdd<Runtime<Device::Type::kNvidia>>",
                "LmAddCudaAdapter<Runtime<Device::Type::kNvidia>, lm_add::BorrowedTensor>",
                "private parent",
                2,
            ),
            ("::CudaAdd;", "::LmAddCudaAdapter;", "constructor inheritance", 1),
        ]
    else:
        name = "LmAddCpuAdapter" if kind == "cpu" else "LmAddCudaAdapter"
        original_name = "Operator" if kind == "cpu" else "CudaAdd"
        guard = (
            "INFINI_OPS_CPU_ADD_ADD_H_"
            if kind == "cpu"
            else "INFINI_OPS_CUDA_ADD_KERNEL_H_"
        )
        old_class = (
            "template <>\nclass Operator<Add, Device::Type::kCpu>"
            if kind == "cpu"
            else "template <typename Backend>\nclass CudaAdd"
        )
        # The CPU class need not be templated in the product: Input is fixed.
        # Keeping it non-dependent also avoids GCC 8's generic-lambda implicit
        # this-capture ICE without changing a single execution/Compute token.
        new_class = (
            "" if kind == "cpu" else "template <typename Backend, typename Input>\n"
        )
        edits = [
            (guard, f"INFINI_OPS_PRIVATE_{name.upper()}_H_", "private guard", 2),
            (
                old_class,
                new_class + f"class INFINIOPS_INTERNAL {name}",
                "private concrete declaration",
                1,
            ),
            (
                f"  {original_name}(const Tensor input, const Tensor other, const double alpha,",
                f"  {name}(const Tensor input, const Tensor other, const double alpha,",
                "owning full constructor name",
                1,
            ),
            (
                f"  {original_name}(const Tensor input, const Tensor other, Tensor out)",
                f"  {name}(const Tensor input, const Tensor other, Tensor out)",
                "owning short constructor name",
                1,
            ),
            (
                f": {original_name}{{input, other, 1.0, out}}",
                f": {name}{{input, other, 1.0, out}}",
                "constructor delegation",
                1,
            ),
        ]
        if kind == "cpu":
            edits.append(
                (
                    " public:\n",
                    " public:\n  using Input = lm_add::BorrowedTensor;\n",
                    "private execution type alias",
                    1,
                )
            )
            edits.append(
                (
                    "  void Compute(const Tensor input, const Tensor other, const double alpha,\n               Tensor out) const {",
                    "  void Compute(const Input input, const Input other, const double alpha,\n               Input out) const {",
                    "Compute execution parameters",
                    1,
                )
            )
        formal = (
            "  void operator()(const Tensor input, const Tensor other, const double alpha,\n"
            "                  Tensor out) const override {"
        )
        execution = (
            "  void run(const Input input, const Input other, const double alpha,\n"
            "           Input out) const {"
        )
        forwarding = (
            formal
            + "\n    run(Input(input), Input(other), alpha, Input(out));\n  }\n\n"
        )
        edits.append(
            (
                formal,
                forwarding + execution,
                "private execution ABI; original public override",
                1,
            )
        )
    for before, after, label, count in edits:
        text = replace(text, before, after, changes, label, count)
    preserved = {}
    if kind == "nvidia":
        signatures = [("  bool capture_safe()", "  bool capture_safe()")]
    else:
        signatures = [(formal, execution)]
        if kind == "cpu":
            signatures.append(("  void Compute(", "  void Compute("))
    for before, after in signatures:
        if body(original, before) != body(text, after):
            raise ValueError("Pinned Add body changed during adaptation")
        preserved[before.split("(")[0].strip()] = digest(body(text, after).encode())
    generated = (
        "// Generated from fixed native Add; see add-execution-audit.json.\n" + text
    ).encode()
    return generated, {
        "source_sha256": digest(raw),
        "generated_sha256": digest(generated),
        "transformations": changes,
        "preserved_body_sha256": preserved,
    }


def write_changed(path, data):
    if path.is_symlink():
        raise ValueError("Generated Add output must not be a symlink")
    if path.exists() and path.read_bytes() == data:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(data)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare(
    native, declarations, lock_path, recipe_path, output, devices, enabled=True
):
    if (
        len(set(devices)) != len(devices)
        or not devices
        or any(d not in {"cpu", "nvidia"} for d in devices)
    ):
        raise ValueError("Invalid Add adapter device selection")
    recipe, lock = read_json(recipe_path), read_json(lock_path)["projects"]["InfiniOps"]
    if (
        set(recipe)
        != {
            "version",
            "transformation_version",
            "revision",
            "default_enabled",
            "operator",
            "full_overload_hash",
            "native_inputs",
            "public_inputs",
        }
        or recipe["version"] != 1
        or recipe["transformation_version"] != 1
        or recipe["revision"] != REVISION
        or lock["revision"] != REVISION
        or recipe["operator"] != "Add"
        or recipe["default_enabled"] is not True
        or recipe["full_overload_hash"] != FULL_HASH
    ):
        raise ValueError("Unreviewed Add adaptation recipe/protocol")
    required = {
        "src/native/cpu/ops/add/add.h",
        "src/native/cuda/ops/add/kernel.h",
        "src/native/cuda/ops/add/kernel.cuh",
        "src/native/cuda/nvidia/ops/add/kernel.h",
    }
    if set(recipe["native_inputs"]) != required or set(recipe["public_inputs"]) != {
        "src/base/add.h"
    }:
        raise ValueError("Incomplete pinned Add inputs")
    manifest = read_json(native / "source-manifest.json")
    if (
        manifest["revision"] != REVISION
        or manifest.get("old_dispatch_imported") is not False
    ):
        raise ValueError("Wrong Add native source provenance")
    source_records = {record["destination"]: record for record in manifest["files"]}
    if len(source_records) != len(manifest["files"]):
        raise ValueError("Duplicate native manifest input")
    inputs = {}
    for scope, root in (("native_inputs", native), ("public_inputs", declarations)):
        for name, expected in recipe[scope].items():
            raw = safe_file(root, name).read_bytes()
            if digest(raw) != expected or lock["files"].get(name) != expected:
                raise ValueError(f"Pinned Add input hash differs: {name}")
            if scope == "native_inputs":
                record = source_records.get(name, {})
                if record.get("source") != name or record.get("sha256") != expected:
                    raise ValueError("Add input differs from original native manifest")
            inputs[name] = raw
    audit = {
        "version": 1,
        "transformation_version": 1,
        "revision": REVISION,
        "enabled": bool(enabled),
        "devices": sorted(devices),
        "operator": "Add",
        "qualified_full_overload_hash": FULL_HASH,
        "short_overload": "unchanged Key default and virtual call",
        "original_manifest_sha256": digest(
            (native / "source-manifest.json").read_bytes()
        ),
        "recipe_sha256": digest(recipe_path.read_bytes()),
        "generator_sha256": digest(Path(__file__).read_bytes()),
        "original_inputs": {name: digest(raw) for name, raw in inputs.items()},
        "generated": {},
        "private_helpers": {
            p.name: digest(p.read_bytes())
            for p in sorted(recipe_path.parent.glob("*.h"))
        },
    }
    generated = {}
    if enabled:
        kinds = (["cpu"] if "cpu" in devices else []) + (
            ["cuda", "nvidia"] if "nvidia" in devices else []
        )
        for kind in kinds:
            name = {
                "cpu": "src/native/cpu/ops/add/add.h",
                "cuda": "src/native/cuda/ops/add/kernel.h",
                "nvidia": "src/native/cuda/nvidia/ops/add/kernel.h",
            }[kind]
            data, record = derive(kind, inputs[name])
            generated[f"lm_add_{kind}.h"] = data
            audit["generated"][f"lm_add_{kind}.h"] = record
    # Validate ownership before writing or deleting anything. Never consume
    # arbitrary paths from a stale/modified generation manifest.
    if output.is_symlink():
        raise ValueError("Generated Add directory must not be a symlink")
    old_owned = set()
    ownership = output / ".generated-files.json"
    if ownership.exists():
        old = read_json(ownership)
        if not isinstance(old, list) or any(
            not isinstance(name, str) or name not in OWNED for name in old
        ):
            raise ValueError("Invalid Add generation ownership manifest")
        old_owned = set(old)
    for name in OWNED:
        if (output / name).is_symlink():
            raise ValueError("Generated Add output must not be a symlink")
    generated["add-execution-audit.json"] = (
        json.dumps(audit, indent=2, sort_keys=True) + "\n"
    ).encode()
    generated[".generated-files.json"] = (
        json.dumps(sorted(set(generated) | {".generated-files.json"})) + "\n"
    ).encode()
    output.mkdir(parents=True, exist_ok=True)
    for name, data in generated.items():
        write_changed(output / name, data)
    for name in old_owned - set(generated):
        (output / name).unlink(missing_ok=True)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "declarations", "lock", "recipe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--devices", nargs="+", choices=("cpu", "nvidia"), required=True
    )
    parser.add_argument("--enabled", choices=("ON", "OFF"), required=True)
    args = parser.parse_args()
    prepare(
        args.native,
        args.declarations,
        args.lock,
        args.recipe,
        args.output,
        args.devices,
        args.enabled == "ON",
    )
