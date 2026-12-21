#ifndef INFINI_OPS_LINKED_TVM_FFI_MOORE_PAGED_SPARSE_ATTENTION_INFINILM_MATE_H_
#define INFINI_OPS_LINKED_TVM_FFI_MOORE_PAGED_SPARSE_ATTENTION_INFINILM_MATE_H_

#include <memory>
#include <mutex>

#include "base/paged_sparse_attention_infinilm.h"

namespace infini::ops {
template <>
class Operator<PagedSparseAttentionInfinilm, Device::Type::kMoore, 16>
    : public PagedSparseAttentionInfinilm {
 public:
  bool capture_safe() const override { return true; }
  Operator(const Tensor q, const Tensor cache, const Tensor indices,
           const Tensor lengths, const Tensor sink,
           const std::optional<Tensor> extra_cache,
           const std::optional<Tensor> extra_indices,
           const std::optional<Tensor> extra_lengths, const Tensor metadata,
           const Tensor splits, const int64_t page_size,
           const int64_t extra_page_size, const double scale, Tensor out);
  ~Operator() override;
  size_t workspace_size_in_bytes() const override;
  void operator()(const Tensor q, const Tensor cache, const Tensor indices,
                  const Tensor lengths, const Tensor sink,
                  const std::optional<Tensor> extra_cache,
                  const std::optional<Tensor> extra_indices,
                  const std::optional<Tensor> extra_lengths,
                  const Tensor metadata, const Tensor splits,
                  const int64_t page_size, const int64_t extra_page_size,
                  const double scale, Tensor out) const override;

 private:
  struct MateState;
  mutable std::unique_ptr<MateState> state_;
  mutable std::mutex mutex_;
};
}  // namespace infini::ops
#endif
