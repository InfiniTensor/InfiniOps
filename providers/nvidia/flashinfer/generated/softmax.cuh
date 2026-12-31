#pragma once

namespace infini::ops::fi {
struct Softmax {
  using Op = contracts::Softmax;
  static constexpr bool pure = true;
  static DataType dtype(const Op::Args &a) { return a.input.dtype(); }

  static Support accepts(const Op::Args &a, const Op::Attrs &v) {
    if (dtype(a) != DataType::kFloat32 || a.out.dtype() != dtype(a))
      return Support::No("FlashInfer online softmax requires FP32 storage");
    if (v.dim != -1 && v.dim != static_cast<int64_t>(a.input.ndim()) - 1)
      return Support::No("FlashInfer online softmax only reduces the last axis");
    // Older SDKs rely on a separate partial-reduction workspace in the
    // split-vocabulary path. Never enter this path with a null workspace.
    const auto width = a.input.size(-1);
    if (width >= 24576 && a.input.numel() / width <= 128)
      return Support::No("FlashInfer split-vocabulary softmax needs workspace");
    return Support::Yes();
  }

  template <class T>
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &) {
    const uint32_t width = a.input.size(-1);
    check(flashinfer::sampling::OnlineSoftmax<float>(
        ptr<float>(a.input), ptr<float>(a.out), a.input.numel() / width, width,
        nullptr, 1.0f, nullptr, 0, false, stream));
  }
};
} // namespace infini::ops::fi
