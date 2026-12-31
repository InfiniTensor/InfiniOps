#pragma once
#include "row_norm.cuh"

namespace infini::ops::fi {
struct FusedQkRmsNorm {
  using Op = contracts::FusedQkRmsNorm;
  static constexpr bool pure = true;
  static DataType dtype(const Op::Args &a) { return a.q.dtype(); }

  static Support accepts(const Op::Args &a, const Op::Attrs &) {
    if (a.q_weight.dtype() != dtype(a) || a.kv_weight.dtype() != dtype(a) ||
        a.kv.dtype() != dtype(a))
      return Support::No("FlashInfer QK normalization needs matching storage");
    if (a.q.numel() / a.q.size(2) + a.kv.numel() / a.kv.size(2) > INT_MAX)
      return Support::No("joint row grid exceeds CUDA limits");
    return Support::Yes();
  }

  template <class T>
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &v) {
    normalize(stream, v.eps, norm_rows<T>(a.q, a.q_weight, a.q_output, a.q.size(2)),
              norm_rows<T>(a.kv, a.kv_weight, a.kv_output, a.kv.size(2)));
  }
};
} // namespace infini::ops::fi
