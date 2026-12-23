"""Derive NVIDIA strict implementations from verified legacy sources."""

import argparse
import hashlib
import json
from pathlib import Path
import re

from verify_native_inputs import REVISION, safe_file, sha


RECURRENT = "src/native/cuda/nvidia/ops/recurrent_gated_delta_rule"
SAMPLING = "src/linked/tvm_ffi/nvidia/ops/top_k_top_p_sampling_from_logits"


def write_changed(path, text):
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8", newline="\n")


def replace(text, before, after):
    if text.count(before) != 1:
        raise ValueError("ambiguous native contract transformation: " + before[:90])
    return text.replace(before, after)


def strict_recurrent(source):
    common = source(f"{RECURRENT}/recurrent_delta_rule_common.cuh")
    zero_output = """      if (valid_value_dim && lane_idx == 0) {
        const ptrdiff_t out_base =
            static_cast<ptrdiff_t>(batch_idx) * out_s0 +
            static_cast<ptrdiff_t>(value_head_idx) * out_s2;
        out[out_base + value_dim_idx] = static_cast<Tdata>(0.0f);
      }
"""
    common = replace(common, zero_output, "")
    common = common.replace("__RECURRENT_DELTA_RULE_COMMON_CUH__", "INFINIOPS_STRICT_RECURRENT_COMMON_CUH")
    common = common.replace("INFINIOP_RECURRENT_DELTA_RULE_", "INFINIOPS_STRICT_RECURRENT_DELTA_RULE_")
    common = common.replace("op::recurrent_gated_delta_rule::cuda", "op::recurrent_gated_delta_rule::strict_cuda")

    launcher = source(f"{RECURRENT}/recurrent_gated_delta_rule_legacy_kernel.cuh")
    launcher = replace(
        launcher,
        '#include "recurrent_delta_rule_common.cuh"',
        '#include "strict_recurrent_common.cuh"\n\nnamespace infini::ops::lm_contract {',
    )
    launcher = replace(launcher, "\n#endif", "\n} // namespace infini::ops::lm_contract\n\n#endif")
    launcher = launcher.replace("__RECURRENT_GATED_DELTA_RULE_KERNEL_CUH__", "INFINIOPS_STRICT_RECURRENT_LAUNCHER_CUH")
    launcher = launcher.replace("op::recurrent_gated_delta_rule::cuda", "op::recurrent_gated_delta_rule::strict_cuda")
    launcher = replace(launcher, "void recurrentGatedDeltaRuleIndexedPoolWarpKernel(",
                       "void strictRecurrentGatedDeltaRuleIndexedPoolWarpKernel(")

    kernel = source(f"{RECURRENT}/kernel.h")
    kernel = replace(kernel, '#include "recurrent_gated_delta_rule_legacy_kernel.cuh"',
                     '#include "strict_recurrent_launcher.cuh"')
    kernel = replace(kernel, "namespace infini::ops {", "namespace infini::ops::lm_contract {")
    kernel = replace(kernel, "template <>\nclass Operator<RecurrentGatedDeltaRule, Device::Type::kNvidia>",
                     "class INFINIOPS_INTERNAL StrictRecurrent")
    kernel = replace(kernel, "  Operator(const Tensor q,", "  StrictRecurrent(const Tensor q,")
    kernel = replace(kernel, "recurrentGatedDeltaRuleIndexedPoolWarpKernel<Data,",
                     "strictRecurrentGatedDeltaRuleIndexedPoolWarpKernel<Data,")
    return {
        "strict_recurrent_common.cuh": common,
        "strict_recurrent_launcher.cuh": launcher,
        "strict_recurrent.h": kernel,
    }


def strict_sampling(source):
    namespace = "namespace infini::ops::lm_contract {"
    header = source(f"{SAMPLING}/flashinfer.h")
    header = replace(header, "namespace infini::ops {", namespace)
    header = header.replace(
        "INFINI_OPS_LINKED_TVM_FFI_NVIDIA_OPS_TOP_K_TOP_P_SAMPLING_FROM_LOGITS_FLASHINFER_H_",
        "INFINIOPS_STRICT_SAMPLING_H",
    )
    header = replace(
        header, "template <>\nclass Operator<TopKTopPSamplingFromLogits, Device::Type::kNvidia, 16>",
        "class INFINIOPS_INTERNAL StrictSampling",
    )
    header = replace(header, "  Operator(const Tensor logits,", "  StrictSampling(const Tensor logits,")
    header = replace(header, "  ~Operator()", "  ~StrictSampling()")

    impl = source(f"{SAMPLING}/flashinfer.cu")
    impl = replace(impl, '#include "' + SAMPLING.removeprefix("src/") + '/flashinfer.h"',
                   '#include "strict_sampling.h"')
    impl = replace(impl, "namespace infini::ops {", namespace)
    impl, count = re.subn(
        r"Operator<TopKTopPSamplingFromLogits, Device::Type::kNvidia,\s*16>::",
        "StrictSampling::", impl,
    )
    if count != 5:
        raise ValueError("native sampling class definitions changed")
    impl = replace(impl, "StrictSampling::Operator(", "StrictSampling::StrictSampling(")
    impl = replace(impl, "StrictSampling::~Operator()", "StrictSampling::~StrictSampling()")
    if impl.count("uint64_t seed, uint64_t offset)") != 2:
        raise ValueError("native sampling packed argument ABI changed")
    impl = impl.replace("uint64_t seed, uint64_t offset)", "int64_t seed, int64_t offset)")
    impl = replace(
        impl,
        """  const auto actual_seed = static_cast<uint64_t>(
      seed.value_or(static_cast<int64_t>(std::random_device{}())));
  const auto actual_offset = static_cast<uint64_t>(offset.value_or(0));""",
        """  // TVM FFI carries integer scalars in an int64 slot. FlashInfer reads
  // this slot as a uint64 seed, so a signed input preserves all its bits.
  const auto actual_seed = seed.value_or(static_cast<int64_t>(std::random_device{}()));
  const auto actual_offset = offset.value_or(0);""",
    )
    return {"strict_sampling.h": header, "strict_sampling.cu": impl}


def generate(native, lock, output):
    fixed = json.loads(lock.read_text(encoding="utf-8"))["projects"]["InfiniOps"]
    if fixed["revision"] != REVISION:
        raise ValueError("unexpected pinned NVIDIA revision")
    source_hashes = {}

    def source(relative):
        data = safe_file(native, relative).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != fixed["files"].get(relative):
            raise ValueError("native variant source differs from lock: " + relative)
        source_hashes[relative] = digest
        return data.decode("utf-8")

    derived = {**strict_recurrent(source), **strict_sampling(source)}
    output.mkdir(parents=True, exist_ok=True)
    for name, text in derived.items():
        write_changed(output / name, text)
    report = {
        "revision": REVISION,
        "source_files": source_hashes,
        "generated_files": {name: sha(output / name) for name in sorted(derived)},
    }
    write_changed(output / "strict-native-audit.json", json.dumps(report, sort_keys=True, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.native, args.lock, args.output)
