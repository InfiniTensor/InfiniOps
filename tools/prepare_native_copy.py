#!/usr/bin/env python3
"""Derive a private NVIDIA Copy preparation adapter; preserve its execution body."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from verify_native_inputs import verify

REVISION = "1ca4777610d77e9063fffdb975ab35da8466104d"
CUDA = "src/native/cuda/ops/copy/kernel.h"
NVIDIA = "src/native/cuda/nvidia/ops/copy/kernel.h"
KERNEL = "src/native/cuda/ops/copy/kernel.cuh"
OWNED = {
    "lm_copy_cuda.h",
    "native/cuda/nvidia/ops/copy/kernel.h",
    "copy/shared_metadata.h",
    "common/weak_resource_cache.h",
    "copy-execution-audit.json",
    ".generated-files.json",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate Copy recipe field: " + key)
            result[key] = value
        return result

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def replace(text, before, after, count=1):
    if text.count(before) != count:
        raise ValueError("ambiguous pinned Copy transformation: " + before[:50])
    return text.replace(before, after)


def derive_cuda(raw):
    original = raw.decode("utf-8")
    text = replace(
        original,
        "INFINI_OPS_CUDA_COPY_KERNEL_H_",
        "INFINI_OPS_PRIVATE_LM_COPY_CUDA_H_",
        2,
    )
    text = replace(
        text,
        "class CudaCopy : public Copy {",
        "class INFINIOPS_INTERNAL LmCudaCopySharedMetadata : public Copy {",
    )
    text = replace(
        text,
        "  CudaCopy(const Tensor input, const bool non_blocking, Tensor out)",
        "  LmCudaCopySharedMetadata(const Tensor input, const bool non_blocking, Tensor out)",
    )
    text = replace(
        text,
        '#include "native/cuda/device_buffer.h"',
        '#include "copy/shared_metadata.h"',
    )
    start = text.index("    auto* d_metadata_ = metadata_.Allocate(metadata_size);")
    end = text.index("\n  }\n\n  void operator()", start)
    preparation = """    size_t offset = 0;
    std::memcpy(metadata.data() + offset, input_shape_.data(), shape_size);
    offset += shape_size;
    std::memcpy(metadata.data() + offset, out_shape_.data(), shape_size);
    offset += shape_size;
    std::memcpy(metadata.data() + offset, input_strides_.data(), strides_size);
    offset += strides_size;
    std::memcpy(metadata.data() + offset, out_strides_.data(), strides_size);
    metadata_ = nvidia::copy_metadata::acquire<Backend>(metadata);
    auto* d_metadata_ = metadata_->data();
    d_input_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_);
    d_out_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_ + shape_size);
    d_input_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + 2 * shape_size);
    d_out_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + 2 * shape_size + strides_size);"""
    text = text[:start] + preparation + text[end:]
    text = replace(
        text,
        "  CudaDeviceBuffer<Backend> metadata_;",
        "  std::shared_ptr<nvidia::copy_metadata::Resource<Backend>> metadata_;",
    )

    def execute(value):
        return value[value.index("  void operator()") : value.index("\n private:")]

    if execute(text) != execute(original):
        raise ValueError("Copy execution body changed")
    return text.encode(), digest(execute(original).encode())


def derive_nvidia(raw):
    text = raw.decode("utf-8")
    text = replace(
        text, '#include "native/cuda/ops/copy/kernel.h"', '#include "lm_copy_cuda.h"'
    )
    text = replace(
        text,
        "CudaCopy<Runtime<Device::Type::kNvidia>>",
        "LmCudaCopySharedMetadata<Runtime<Device::Type::kNvidia>>",
        2,
    )
    return replace(text, "::CudaCopy;", "::LmCudaCopySharedMetadata;").encode()


def target(root, name):
    if name not in OWNED:
        raise ValueError("unowned Copy output")
    path = root
    if path.is_symlink():
        raise ValueError("Copy output must not be a symlink")
    for part in Path(name).parts:
        path /= part
        if path.is_symlink():
            raise ValueError("Copy output ancestors must not be symlinks")
    return path


def write(path, data):
    if path.exists() and path.read_bytes() == data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
        temporary = Path(stream.name)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare(native, declarations, lock, recipe_path, output, enabled, devices):
    verify(native, declarations, lock)
    recipe = read(recipe_path)
    if recipe.get("version") != 1 or recipe.get("revision") != REVISION:
        raise ValueError("unreviewed Copy recipe")
    for name, expected in recipe["native_inputs"].items():
        if name not in {CUDA, NVIDIA, KERNEL, "src/native/cuda/device_buffer.h"}:
            raise ValueError("unexpected Copy source path")
        if digest((native / name).read_bytes()) != expected:
            raise ValueError("pinned Copy source fingerprint differs")
    if set(recipe["native_inputs"]) != {
        CUDA,
        NVIDIA,
        KERNEL,
        "src/native/cuda/device_buffer.h",
    }:
        raise ValueError("incomplete pinned Copy inputs")
    output = Path(output)
    for root in (native, declarations, recipe_path.parent):
        if (
            output.resolve() == root.resolve()
            or root.resolve() in output.resolve().parents
        ):
            raise ValueError("Copy outputs must stay outside source inputs")
    active = bool(enabled and "nvidia" in devices)
    files = {}
    execution_hash = None
    if active:
        files["lm_copy_cuda.h"], execution_hash = derive_cuda(
            (native / CUDA).read_bytes()
        )
        files["native/cuda/nvidia/ops/copy/kernel.h"] = derive_nvidia(
            (native / NVIDIA).read_bytes()
        )
        providers = Path(__file__).resolve().parents[1] / "providers"
        files["copy/shared_metadata.h"] = (
            providers / "nvidia/cuda/copy/shared_metadata.h"
        ).read_bytes()
        files["common/weak_resource_cache.h"] = (
            providers / "common/weak_resource_cache.h"
        ).read_bytes()
    audit = {
        "version": 1,
        "revision": REVISION,
        "enabled": active,
        "scope": "NVIDIA Copy immutable descriptor preparation only",
        "legacy_route": {"operator": "copy", "device": "nvidia", "slot": 0},
        "native_inputs": recipe["native_inputs"],
        "execution_body_sha256": execution_hash,
        "kernel_sha256": recipe["native_inputs"][KERNEL],
        "generated": {name: digest(data) for name, data in files.items()},
        "cache": {
            "ownership": "weak index, prepared objects own resources",
            "max_entries": 256,
            "key": "CUDA context lifetime ID and all descriptor bytes",
            "mutable_state_cached": False,
            "reuse_eligibility": "nonblocking event completion query; pending descriptors are not reused",
            "execution_waits_added": False,
        },
        "selection_or_default_changed": False,
    }
    files["copy-execution-audit.json"] = (json.dumps(audit, indent=2) + "\n").encode()
    files[".generated-files.json"] = (
        json.dumps(sorted(files), indent=2) + "\n"
    ).encode()
    # Check every owned output before modifying any of them. Leave foreign
    # files alone, including when switching the private adapter OFF.
    paths = {name: target(output, name) for name in OWNED}
    for name in OWNED - files.keys():
        paths[name].unlink(missing_ok=True)
    for name, data in files.items():
        write(paths[name], data)
    return audit


def main():
    parser = argparse.ArgumentParser()
    for name in ("native", "declarations", "lock", "recipe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--enabled", choices=("ON", "OFF"), required=True)
    parser.add_argument(
        "--devices", nargs="+", choices=("cpu", "nvidia"), required=True
    )
    a = parser.parse_args()
    prepare(
        a.native,
        a.declarations,
        a.lock,
        a.recipe,
        a.output,
        a.enabled == "ON",
        a.devices,
    )


if __name__ == "__main__":
    main()
