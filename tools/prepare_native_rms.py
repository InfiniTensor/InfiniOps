#!/usr/bin/env python3
"""Derive the reviewed private RmsNorm execution adapter from hash-locked inputs.

The old sources and kernel bodies are never edited. This intentionally handles
one pinned RmsNorm implementation, not arbitrary operators or unreviewed providers.
"""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

REVISION = "1ca4777610d77e9063fffdb975ab35da8466104d"
FULL_HASH = "514d0712d8a0ba3e38eb11e2e80d8046f715616b7e0fee0bdd0a3897945d5c36"
SHORT_HASH = "450478145c9c0e907f5e257ce04767318e8e92786865ba30c36d1b72c5021f2d"
BASE_HASH = "bdd7d18c2c3c62d02fe2682ac3ec3ad568e99ff7cd81d299801cd6825920aa21"
OWNED = {
    "lm_rms_prepared_metadata.h",
    "lm_rms_cpu.h",
    "lm_rms_cuda.h",
    "lm_rms_nvidia.h",
    "rms-execution-audit.json",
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
        raise ValueError("Invalid RmsNorm recipe input path")
    target = root
    for part in path.parts:
        target /= part
        if target.is_symlink():
            raise ValueError("RmsNorm adapter inputs must not contain symlinks")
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


def section(text, first, last):
    start = text.index(first)
    return text[start : text.index(last, start)]


def derive_prepared_metadata(raw):
    if digest(raw) != BASE_HASH:
        raise ValueError("Unreviewed RMS preparation base")
    original = raw.decode("utf-8").replace("\r\n", "\n")
    text, changes = original, []
    edits = [
        (
            "INFINI_OPS_BASE_RMS_NORM_H_",
            "INFINI_OPS_PRIVATE_LM_RMS_PREPARED_METADATA_H_",
            "private guard",
            2,
        ),
        (
            "class RmsNorm : public Operator<RmsNorm> {",
            "class INFINIOPS_INTERNAL LmRmsPreparedMetadata : public OperatorBase {",
            "private owning metadata base",
            1,
        ),
        (
            " public:\n",
            " public:\n"
            "  template <class Key = RmsNorm, class... Args>\n"
            "  static auto supports(const Args &...args) -> decltype(Key::supports(args...)) {\n"
            "    return Key::supports(args...);\n"
            "  }\n",
            "forward optional public qualification without inheriting public storage",
            1,
        ),
        (
            "RmsNorm(const Tensor input, const Tensor weight, float eps, Tensor out)",
            "LmRmsPreparedMetadata(const Tensor &input, const Tensor &weight, float eps, const Tensor &out)",
            "full constructor references",
            1,
        ),
        (
            "RmsNorm(const Tensor input, const Tensor weight, Tensor out)",
            "LmRmsPreparedMetadata(const Tensor &input, const Tensor &weight, const Tensor &out)",
            "short constructor references",
            1,
        ),
        (
            ": RmsNorm{input, weight, 1e-6f, out}",
            ": LmRmsPreparedMetadata{input, weight, 1e-6f, out}",
            "unchanged short constructor epsilon",
            1,
        ),
    ]
    for before, after, label, count in edits:
        text = replace(text, before, after, changes, label, count)
    preserved = {}
    for label, first, last in (
        ("initializer_and_assertion", "      : input_shape_", "\n\n  "),
        ("nine_owning_fields", " protected:", "\n};"),
    ):
        expected = section(original, first, last)
        if section(text, first, last) != expected:
            raise ValueError("Pinned RMS preparation metadata changed")
        preserved[label] = digest(expected.encode())
    generated = (
        "// Private owning preparation metadata; see rms-execution-audit.json.\n" + text
    ).encode()
    return generated, {
        "source_sha256": digest(raw),
        "generated_sha256": digest(generated),
        "transformations": changes,
        "preserved_body_sha256": preserved,
    }


def derive(kind, raw, prepared_metadata=True):
    original = raw.decode("utf-8").replace("\r\n", "\n")
    text, changes = original, []
    formal = (
        "  void operator()(const Tensor input, const Tensor weight, float eps,\n"
        "                  Tensor out) const override {"
    )
    execution = (
        "  void run(const Input input, const Input weight, float eps,\n"
        "           Input out) const {"
    )
    forwarding = (
        formal + "\n    run(Input(input), Input(weight), eps, Input(out));\n  }\n\n"
    )
    if kind == "cpu":
        edits = [
            (
                "INFINI_OPS_CPU_RMS_NORM_H_",
                "INFINI_OPS_PRIVATE_LM_RMS_CPU_H_",
                "private guard",
                2,
            ),
            (
                "template <>\nclass Operator<RmsNorm, Device::Type::kCpu>",
                "class INFINIOPS_INTERNAL LmRmsCpuAdapter",
                "private concrete",
                1,
            ),
            (
                " public:\n",
                " public:\n  using Input = lm_rms::BorrowedTensor;\n",
                "execution type",
                1,
            ),
            (
                "  void Compute(const Tensor input, const Tensor weight, float eps,\n               Tensor out) const {",
                "  void Compute(const Input input, const Input weight, float eps,\n               Input out) const {",
                "Compute execution arguments",
                1,
            ),
        ]
    elif kind == "cuda":
        edits = [
            (
                "INFINI_OPS_CUDA_RMS_NORM_KERNEL_H_",
                "INFINI_OPS_PRIVATE_LM_RMS_CUDA_H_",
                "private guard",
                2,
            ),
            (
                "template <typename Backend>\nclass CudaRmsNorm",
                "template <typename Backend, typename Input>\nclass INFINIOPS_INTERNAL LmRmsCudaAdapter",
                "private concrete",
                1,
            ),
        ]
    elif kind == "nvidia":
        edits = [
            (
                "INFINI_OPS_NVIDIA_RMS_NORM_KERNEL_H_",
                "INFINI_OPS_PRIVATE_LM_RMS_NVIDIA_H_",
                "private guard",
                2,
            ),
            (
                '"native/cuda/ops/rms_norm/kernel.h"',
                '"lm_rms_cuda.h"',
                "private parent include",
                1,
            ),
            (
                "template <>\nclass Operator<RmsNorm, Device::Type::kNvidia>",
                "class INFINIOPS_INTERNAL LmRmsNvidiaAdapter",
                "private concrete",
                1,
            ),
            (
                "CudaRmsNorm<Runtime<Device::Type::kNvidia>>",
                "LmRmsCudaAdapter<Runtime<Device::Type::kNvidia>, lm_rms::BorrowedTensor>",
                "private parent",
                2,
            ),
            (
                " public:\n",
                " public:\n  using Input = lm_rms::BorrowedTensor;\n",
                "execution type",
                1,
            ),
            (
                "    Base::operator()(input, weight, eps, out);",
                "    Base::run(input, weight, eps, out);",
                "forward identical borrowed arguments to parent",
                1,
            ),
        ]
    else:
        raise ValueError("Unknown RMS adapter kind")
    if prepared_metadata and kind in {"cpu", "cuda"}:
        edits.extend(
            [
                (
                    '#include "base/rms_norm.h"',
                    '#include "lm_rms_prepared_metadata.h"',
                    "private preparation include",
                    1,
                ),
                (
                    ": public RmsNorm",
                    ": public LmRmsPreparedMetadata",
                    "private owning preparation base",
                    1,
                ),
                (
                    "using RmsNorm::RmsNorm;",
                    "using LmRmsPreparedMetadata::LmRmsPreparedMetadata;",
                    "reference constructors",
                    1,
                ),
            ]
        )
    if kind in {"cpu", "nvidia"}:
        # The short entry must call this concrete's run, especially NVIDIA's
        # empty-output guard. It must not use a Key/CRTP cast or CUDA parent run.
        forwarding += (
            "  void operator()(const Tensor input, const Tensor weight, Tensor out) const override {\n"
            "    run_short(Input(input), Input(weight), Input(out));\n  }\n\n"
            "  void run_short(const Input input, const Input weight, Input out) const {\n"
            "    run(input, weight, eps_, out);\n  }\n\n"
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
    original_body = body(original, formal)
    if kind == "nvidia":
        # Only the name of the adapted parent entry changes. The empty-output
        # guard remains in the concrete NVIDIA override and is not bypassed.
        original_body = original_body.replace("Base::operator()", "Base::run")
    if original_body != body(text, execution):
        raise ValueError("Pinned RMS execution body changed during adaptation")
    preserved = {"execution": digest(original_body.encode())}
    if kind == "cpu":
        if body(original, "  void Compute(") != body(text, "  void Compute("):
            raise ValueError("Pinned RMS CPU mathematical body changed")
        preserved["Compute"] = digest(body(original, "  void Compute(").encode())
    if kind == "nvidia":
        if body(original, "  bool capture_safe()") != body(
            text, "  bool capture_safe()"
        ):
            raise ValueError("Pinned RMS capture safety changed")
        preserved["capture_safe"] = digest(
            body(original, "  bool capture_safe()").encode()
        )
        preserved["original_empty_guard_body"] = digest(body(original, formal).encode())
    generated = (
        "// Generated from fixed native RMS; see rms-execution-audit.json.\n" + text
    ).encode()
    return generated, {
        "source_sha256": digest(raw),
        "generated_sha256": digest(generated),
        "transformations": changes,
        "preserved_body_sha256": preserved,
    }


def write_changed(path, data):
    if path.is_symlink():
        raise ValueError("Generated RmsNorm output must not be a symlink")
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
    native,
    declarations,
    lock_path,
    recipe_path,
    output,
    devices,
    enabled=True,
    prepared_metadata=True,
):
    if type(enabled) is not bool or type(prepared_metadata) is not bool:
        raise ValueError("RMS adapter options must be boolean")
    if (
        len(set(devices)) != len(devices)
        or not devices
        or any(d not in {"cpu", "nvidia"} for d in devices)
    ):
        raise ValueError("Invalid RmsNorm adapter device selection")
    recipe, lock = read_json(recipe_path), read_json(lock_path)["projects"]["InfiniOps"]
    if (
        set(recipe)
        != {
            "version",
            "transformation_version",
            "revision",
            "default_enabled",
            "default_prepared_metadata",
            "operator",
            "full_overload_hash",
            "native_inputs",
            "public_inputs",
        }
        or recipe["version"] != 2
        or recipe["transformation_version"] != 2
        or recipe["revision"] != REVISION
        or lock["revision"] != REVISION
        or recipe["operator"] != "RmsNorm"
        or recipe["default_enabled"] is not True
        or recipe["default_prepared_metadata"] is not True
        or recipe["full_overload_hash"] != FULL_HASH
    ):
        raise ValueError("Unreviewed RmsNorm adaptation recipe/protocol")
    required = {
        "src/native/cpu/ops/rms_norm/rms_norm.h",
        "src/native/cuda/ops/rms_norm/kernel.h",
        "src/native/cuda/ops/rms_norm/kernel.cuh",
        "src/native/cuda/nvidia/ops/rms_norm/kernel.h",
    }
    if set(recipe["native_inputs"]) != required or set(recipe["public_inputs"]) != {
        "src/base/rms_norm.h"
    }:
        raise ValueError("Incomplete pinned RmsNorm inputs")
    manifest = read_json(native / "source-manifest.json")
    if (
        manifest["revision"] != REVISION
        or manifest.get("old_dispatch_imported") is not False
    ):
        raise ValueError("Wrong RmsNorm native source provenance")
    source_records = {record["destination"]: record for record in manifest["files"]}
    if len(source_records) != len(manifest["files"]):
        raise ValueError("Duplicate native manifest input")
    inputs = {}
    for scope, root in (("native_inputs", native), ("public_inputs", declarations)):
        for name, expected in recipe[scope].items():
            raw = safe_file(root, name).read_bytes()
            if digest(raw) != expected or lock["files"].get(name) != expected:
                raise ValueError(f"Pinned RmsNorm input hash differs: {name}")
            if scope == "native_inputs":
                record = source_records.get(name, {})
                if record.get("source") != name or record.get("sha256") != expected:
                    raise ValueError(
                        "RmsNorm input differs from original native manifest"
                    )
            inputs[name] = raw
    audit = {
        "version": 2,
        "transformation_version": 2,
        "revision": REVISION,
        "enabled": bool(enabled),
        "devices": sorted(devices),
        "operator": "RmsNorm",
        "qualified_full_overload_hash": FULL_HASH,
        "qualified_short_overload_hash": SHORT_HASH,
        "short_overload": "explicit most-derived run with constructor epsilon",
        "prepared_metadata_requested": prepared_metadata,
        "prepared_metadata_enabled": enabled and prepared_metadata,
        "preparation_base_sha256": BASE_HASH,
        "preparation": "private owning const-reference constructors"
        if enabled and prepared_metadata
        else "original public Key owning constructors",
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
        if prepared_metadata:
            name = "lm_rms_prepared_metadata.h"
            data, record = derive_prepared_metadata(inputs["src/base/rms_norm.h"])
            generated[name], audit["generated"][name] = data, record
        kinds = (["cpu"] if "cpu" in devices else []) + (
            ["cuda", "nvidia"] if "nvidia" in devices else []
        )
        for kind in kinds:
            name = {
                "cpu": "src/native/cpu/ops/rms_norm/rms_norm.h",
                "cuda": "src/native/cuda/ops/rms_norm/kernel.h",
                "nvidia": "src/native/cuda/nvidia/ops/rms_norm/kernel.h",
            }[kind]
            data, record = derive(kind, inputs[name], prepared_metadata)
            generated[f"lm_rms_{kind}.h"] = data
            audit["generated"][f"lm_rms_{kind}.h"] = record
    # Validate ownership before writing or deleting anything. Never consume
    # arbitrary paths from a stale/modified generation manifest.
    if output.is_symlink():
        raise ValueError("Generated RmsNorm directory must not be a symlink")
    old_owned = set()
    ownership = output / ".generated-files.json"
    if ownership.exists():
        old = read_json(ownership)
        if not isinstance(old, list) or any(
            not isinstance(name, str) or name not in OWNED for name in old
        ):
            raise ValueError("Invalid RmsNorm generation ownership manifest")
        old_owned = set(old)
    for name in OWNED:
        if (output / name).is_symlink():
            raise ValueError("Generated RmsNorm output must not be a symlink")
    generated["rms-execution-audit.json"] = (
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
    parser.add_argument("--prepared-metadata", choices=("ON", "OFF"), default="ON")
    args = parser.parse_args()
    prepare(
        args.native,
        args.declarations,
        args.lock,
        args.recipe,
        args.output,
        args.devices,
        args.enabled == "ON",
        args.prepared_metadata == "ON",
    )
