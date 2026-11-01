"""Generate an auditable Add-only execution-view experiment; never edit inputs."""

import argparse
import hashlib
import json
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def replace_once(text, old, new, changes, label):
    count = text.count(old)
    if count != 1:
        raise ValueError(f"{label}: expected exactly one match, got {count}")
    changes.append({"label": label, "count": count, "before": old, "after": new})
    return text.replace(old, new)


def body(text, signature):
    start = text.index("{", text.index(signature))
    depth = 1
    end = start + 1
    while depth:
        depth += (text[end] == "{") - (text[end] == "}")
        end += 1
    return text[start:end]


def generate(source, output):
    output.mkdir(parents=True, exist_ok=False)
    native = source / "providers/lm_native/src"
    report = {"scope": "experimental Add only; not a release artifact", "files": {}}
    original_operator = (
        "  void operator()(const Tensor input, const Tensor other, const double alpha,\n"
        "                  Tensor out) const override {"
    )
    run_operator = (
        "  void run(const Input input, const Input other, const double alpha,\n"
        "           Input out) const {"
    )
    public_override = (
        "  // Public virtual signature remains the original RT TensorView ABI.\n"
        "  void operator()(const Tensor input, const Tensor other, const double alpha,\n"
        "                  Tensor out) const override {\n"
        "    run(Input(input), Input(other), alpha, Input(out));\n"
        "  }\n\n"
    )
    for kind, path in (
        ("cpu", "native/cpu/ops/add/add.h"),
        ("cuda", "native/cuda/ops/add/kernel.h"),
    ):
        raw = (native / path).read_bytes()
        original = raw.decode("utf-8").replace("\r\n", "\n")
        text, changes = original, []
        if kind == "cpu":
            edits = [
                ("template <>\nclass Operator<Add, Device::Type::kCpu>",
                 "template <typename Input>\nclass CpuAdapter", "class template"),
                ("  Operator(const Tensor input, const Tensor other, const double alpha,",
                 "  CpuAdapter(const Tensor input, const Tensor other, const double alpha,", "full constructor name"),
                ("  Operator(const Tensor input, const Tensor other, Tensor out)",
                 "  CpuAdapter(const Tensor input, const Tensor other, Tensor out)", "short constructor name"),
                (": Operator{input, other, 1.0, out}", ": CpuAdapter{input, other, 1.0, out}", "constructor delegation"),
                ("  void Compute(const Tensor input, const Tensor other, const double alpha,\n               Tensor out) const {",
                 "  void Compute(const Input input, const Input other, const double alpha,\n               Input out) const {", "Compute parameter ABI"),
            ]
        else:
            edits = [
                ("template <typename Backend>\nclass CudaAdd",
                 "template <typename Backend, typename Input>\nclass CudaAdapter", "class template"),
                ("  CudaAdd(const Tensor input, const Tensor other, const double alpha,",
                 "  CudaAdapter(const Tensor input, const Tensor other, const double alpha,", "full constructor name"),
                ("  CudaAdd(const Tensor input, const Tensor other, Tensor out)",
                 "  CudaAdapter(const Tensor input, const Tensor other, Tensor out)", "short constructor name"),
                (": CudaAdd{input, other, 1.0, out}", ": CudaAdapter{input, other, 1.0, out}", "constructor delegation"),
            ]
        for old, new, label in edits:
            text = replace_once(text, old, new, changes, label)
        text = replace_once(text, original_operator, public_override + run_operator,
                            changes, "execution parameter ABI plus original public override")
        if body(original, original_operator) != body(text, run_operator):
            raise ValueError("Native execution body changed")
        preserved = {"execution_body_sha256": sha(body(text, run_operator).encode())}
        if kind == "cpu":
            if body(original, "  void Compute(") != body(text, "  void Compute("):
                raise ValueError("CPU Compute body changed")
            preserved["compute_body_sha256"] = sha(body(text, "  void Compute(").encode())
        generated = ("// Experimental mechanically derived adapter; see transformations.json.\n" + text).encode()
        (output / f"{kind}_adapter.h").write_bytes(generated)
        report["files"][path] = {
            "source_sha256": sha(raw), "generated_sha256": sha(generated),
            "transformations": changes, "preserved": preserved,
        }
    # The device kernel is only included from the pinned source, never rewritten.
    path = "native/cuda/ops/add/kernel.cuh"
    report["unmodified_device_kernel"] = {"path": path, "sha256": sha((native / path).read_bytes())}
    (output / "transformations.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.source, args.output)
