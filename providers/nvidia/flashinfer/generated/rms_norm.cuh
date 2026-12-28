#pragma once

namespace infini::ops::fi {
struct RmsNorm {
  using Op = contracts::RmsNorm;
  static constexpr bool pure = true;
  static DataType dtype(const Op::Args &a) { return a.input.dtype(); }

  static Support accepts(const Op::Args &a, const Op::Attrs &) {
    if (a.input.data() == a.out.data() || a.weight.dtype() != dtype(a))
      return Support::No("FlashInfer RMSNorm needs disjoint input/output and matching weight dtype");
    return Support::Yes();
  }

  template <class T>
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &v) {
    const uint32_t d = a.input.size(-1);
    check(flashinfer::norm::RMSNorm(ptr<T>(a.input), ptr<T>(a.weight), ptr<T>(a.out),
                                   a.input.numel() / d, d, d, d, v.eps, false, stream));
  }
};
} // namespace infini::ops::fi
