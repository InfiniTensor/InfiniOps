#pragma once
#include "row_norm.cuh"

namespace infini::ops::fi {
struct RmsNormResidualFp32 {
  using Op = contracts::RmsNormResidualFp32;
  static constexpr bool pure = true;
  static DataType dtype(const Op::Args &a) { return a.input.dtype(); }

  static Support accepts(const Op::Args &a, const Op::Attrs &) {
    if (a.post_residual || a.residual.dtype() != dtype(a) || a.weight.dtype() != dtype(a) ||
        a.residual_out.dtype() != dtype(a))
      return Support::No("FlashInfer residual RMSNorm needs matching storage and no post-residual");
    return Support::Yes();
  }

  template <class T>
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &v) {
    auto rows = norm_rows<T>(a.input, a.weight, a.out, a.input.size(-1));
    rows.residual = ptr<T>(a.residual);
    rows.sum = ptr<T>(a.residual_out);
    normalize(stream, v.eps, rows);
  }
};
} // namespace infini::ops::fi
