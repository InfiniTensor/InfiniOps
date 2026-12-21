#pragma once
#include <algorithm>

#include "base/paged_index_scores.h"
#include "native/cuda/hygon/ops/paged_index_scores/kernel.cuh"
#include "native/cuda/hygon/runtime_.h"
namespace infini::ops {
template <>
class Operator<PagedIndexScores, Device::Type::kHygon>
    : public PagedIndexScores {
 public:
  using PagedIndexScores::PagedIndexScores;
  bool capture_safe() const override { return true; }
  void operator()(const Tensor query, const Tensor weights, const Tensor keys,
                  const Tensor pages, const Tensor requests,
                  const Tensor lengths, std::optional<Tensor> blocks,
                  int64_t page_size, int64_t block_size,
                  Tensor scores) const override {
    if (!scores.numel()) return;
    paged_index_scores::Score<<<std::min<size_t>(65535, scores.numel()), 128, 0,
                                static_cast<cudaStream_t>(stream_)>>>(
        static_cast<const __nv_bfloat16*>(query.data()),
        static_cast<const __nv_bfloat16*>(weights.data()),
        static_cast<const uint8_t*>(keys.data()),
        static_cast<const int*>(pages.data()),
        static_cast<const int*>(requests.data()),
        static_cast<const int*>(lengths.data()),
        blocks ? static_cast<const int*>(blocks->data()) : nullptr, page_size,
        block_size, static_cast<float*>(scores.data()), scores.numel(),
        scores.size(1), query.size(1), query.size(2), pages.size(0),
        pages.size(1), keys.size(0));
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("PagedIndexScores launch failed");
  }
};
}  // namespace infini::ops
