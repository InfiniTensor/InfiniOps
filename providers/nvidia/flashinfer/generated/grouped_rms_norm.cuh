#pragma once
#include "row_norm.cuh"

namespace infini::ops::fi {
struct GroupedRmsNorm {
  using Op = contracts::GroupedRmsNorm;
  static constexpr bool pure = true;
  static DataType dtype(const Op::Args &a) { return a.input.dtype(); }

  static Support accepts(const Op::Args &a, const Op::Attrs &v) {
    if (a.weight.dtype() != dtype(a) || a.out.dtype() != dtype(a))
      return Support::No("FlashInfer grouped RMSNorm needs matching storage");
    if (v.group_size <= 0 || a.input.size(-1) % v.group_size)
      return Support::No("expected a positive group width dividing the feature dimension");
    return Support::Yes();
  }

  template <class T>
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &v) {
    const unsigned width = v.group_size;
    normalize(stream, v.eps, norm_rows<T>(a.input, a.weight, a.out, width, a.input.size(-1) / width));
  }
};
} // namespace infini::ops::fi
