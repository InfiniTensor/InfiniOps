// SPDX-License-Identifier: Apache-2.0
#ifndef INFINI_OPS_MOORE_SPARSE_INDEXER_TOPK_KERNEL_H_
#define INFINI_OPS_MOORE_SPARSE_INDEXER_TOPK_KERNEL_H_

#include <musa_runtime.h>

#include "base/sparse_indexer_topk.h"
#include "kernel.cuh"

namespace infini::ops {

template <>
class Operator<SparseIndexerTopk, Device::Type::kMoore>
    : public SparseIndexerTopk {
 public:
  static bool supports(const Tensor logits, const Tensor, const Tensor,
                       const int64_t topk, const Tensor out) {
    return logits.dtype() == DataType::kFloat32 &&
           (out.dtype() == DataType::kInt32 ||
            out.dtype() == DataType::kInt64) &&
           logits.ndim() == 2 && out.ndim() == 2 && topk >= 0 && topk <= 512 &&
           (!logits.numel() || logits.stride(1) == 1) &&
           (!out.numel() || out.stride(1) == 1);
  }

  bool capture_safe() const override { return true; }

  Operator(const Tensor logits, const Tensor row_starts, const Tensor row_ends,
           const int64_t topk, Tensor out)
      : SparseIndexerTopk(logits, row_starts, row_ends, topk, out) {
    assert(supports(logits, row_starts, row_ends, topk, out));
  }

  void operator()(const Tensor logits, const Tensor row_starts,
                  const Tensor row_ends, const int64_t topk,
                  Tensor out) const override {
    if (!logits.size(0) || !topk) return;
    DispatchFunc<List<DataType::kInt32, DataType::kInt64>>(
        out.dtype(),
        [&](auto dtype) {
          using T = TypeMapType<Device::Type::kMoore, decltype(dtype)::value>;
          moore_sparse_indexer_topk_detail::sparse_indexer_topk_radix_kernel<T>
              <<<logits.size(0),
                 moore_sparse_indexer_topk_detail::kRadixThreads, 0,
                 static_cast<musaStream_t>(stream_)>>>(
                  static_cast<const float*>(logits.data()), logits.stride(0),
                  logits.stride(1), logits.size(1), static_cast<T*>(out.data()),
                  out.stride(0), out.stride(1), logits.size(0), topk,
                  row_starts.data(), row_starts.stride(0),
                  row_starts.dtype() == DataType::kInt64, row_ends.data(),
                  row_ends.stride(0), row_ends.dtype() == DataType::kInt64);
        },
        "Moore SparseIndexerTopk");
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess && "Moore SparseIndexerTopk launch failed.");
  }
};
}  // namespace infini::ops
#endif
