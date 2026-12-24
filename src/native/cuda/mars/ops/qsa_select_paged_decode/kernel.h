#ifndef INFINI_OPS_MARS_QSA_SELECT_PAGED_DECODE_KERNEL_H_
#define INFINI_OPS_MARS_QSA_SELECT_PAGED_DECODE_KERNEL_H_

#include "base/qsa_select_paged_decode.h"
#include "native/cuda/mars/ops/qsa_selection.cuh"
#include "native/cuda/mars/runtime_.h"

namespace infini::ops {

template <>
class Operator<QsaSelectPagedDecode, Device::Type::kMars>
    : public QsaSelectPagedDecode {
 public:
  using QsaSelectPagedDecode::QsaSelectPagedDecode;
  bool capture_safe() const override { return true; }

  void operator()(const Tensor q, const Tensor k_cache, const Tensor page_table,
                  const Tensor visible_blocks, int64_t token_topk,
                  int64_t compress_ratio, int64_t decode_query_len,
                  Tensor block_indices) const override {
    const auto stream =
        static_cast<Runtime<Device::Type::kMars>::Stream>(stream_);
    using mars_qsa_select::Bf;
    const int64_t capacity = page_table.size(1) * k_cache.size(1);
    if (q.size(0) > INT_MAX || q.size(1) != 4 || q.size(2) != 128 ||
        q.dtype() != DataType::kBFloat16 || block_indices.size(1) > 1024 ||
        capacity > INT_MAX || (capacity > 1024 && block_indices.size(1) > 512))
      throw std::invalid_argument(
          "qsa_select_paged_decode: Mars supports BF16 4x128 with top-k <= 512 for long sequences");
    if (!q.size(0)) return;
    mars_qsa_select::Select<<<q.size(0), 512, 0, stream>>>(
        static_cast<const Bf*>(q.data()),
        static_cast<const Bf*>(k_cache.data()),
        static_cast<const int*>(page_table.data()), nullptr,
        static_cast<const int*>(visible_blocks.data()),
        static_cast<int*>(block_indices.data()), page_table.size(0),
        decode_query_len, k_cache.size(0), k_cache.size(1), page_table.size(1),
        block_indices.size(1), capacity);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MARS_QSA_SELECT_PAGED_DECODE_KERNEL_H_
