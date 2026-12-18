#ifndef INFINI_OPS_MOORE_PAGED_INDEXER_TOPK_INFINILM_KERNEL_H_
#define INFINI_OPS_MOORE_PAGED_INDEXER_TOPK_INFINILM_KERNEL_H_
#include "base/paged_indexer_topk_infinilm.h"
#include "kernel.cuh"
namespace infini::ops {
template <>
class Operator<PagedIndexerTopkInfinilm, Device::Type::kMoore>
    : public PagedIndexerTopkInfinilm {
 public:
  using PagedIndexerTopkInfinilm::PagedIndexerTopkInfinilm;
  bool capture_safe() const override { return true; }
  void operator()(const Tensor logits, const Tensor starts, const Tensor ends,
                  Tensor output) const override {
    if (!output.numel()) return;
    moore_sparse_indexer_topk_detail::PagedTop512<8>
        <<<output.size(0) * output.size(1), 256, 0,
           static_cast<musaStream_t>(stream_)>>>(
            static_cast<const float*>(logits.data()), logits.size(1),
            static_cast<const int*>(starts.data()),
            static_cast<const int*>(ends.data()), output.size(1),
            static_cast<int*>(output.data()));
    if (musaGetLastError() != musaSuccess)
      throw std::runtime_error("Moore paged index selection failed");
  }
};
}  // namespace infini::ops
#endif
