#pragma once

namespace infini::ops::fi {
struct FusedAddRmsNorm {
  using Op = contracts::FusedAddRmsNorm;
  static constexpr bool pure = false;
  static DataType dtype(const Op::Args &a) { return a.input.dtype(); }

  static Support accepts(const Op::Args &a, const Op::Attrs &) {
    // FlashInfer normalizes the unrounded FP32 sum. The public contract
    // normalizes the stored residual. These coincide only for FP32 storage.
    if (!a.weight || dtype(a) != DataType::kFloat32 ||
        a.weight->dtype() != DataType::kFloat32)
      return Support::No("FlashInfer fused residual needs FP32 storage and a weight");
    // Leave one float per warp alongside the per-row FP32 reduction buffer.
    if (a.input.size(-1) > 48 * 1024 / sizeof(float) - 32)
      return Support::No("FlashInfer fused residual exceeds the shared memory budget");
    return Support::Yes();
  }

  template <class T>
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &v) {
    const uint32_t d = a.input.size(-1);
    check(flashinfer::norm::FusedAddRMSNorm(ptr<float>(a.input), ptr<float>(a.residual),
          ptr<float>(*a.weight), a.input.numel() / d, d, d, d, v.epsilon, false, stream));
  }
};
} // namespace infini::ops::fi
