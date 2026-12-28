#pragma once

namespace infini::ops::fi {
struct LayerNorm {
  using Op = contracts::LayerNorm;
  static constexpr bool pure = true;
  static DataType dtype(const Op::Args &a) { return a.input.dtype(); }

  static Support accepts(const Op::Args &a, const Op::Attrs &) {
    if (a.input.data() == a.out.data() || a.weight.dtype() != dtype(a) ||
        (a.bias && a.bias->dtype() != dtype(a)))
      return Support::No("FlashInfer LayerNorm needs disjoint input/output and matching affine dtype");
    return Support::Yes();
  }

  template <class T>
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &v) {
    const uint32_t d = a.input.size(-1);
    check(flashinfer::norm::LayerNorm<T, T>(ptr<T>(a.input), ptr<T>(a.weight),
          a.bias ? ptr<T>(*a.bias) : nullptr, ptr<T>(a.out), a.input.numel() / d, d, v.eps, stream));
    check(cudaGetLastError());
  }
};
} // namespace infini::ops::fi
