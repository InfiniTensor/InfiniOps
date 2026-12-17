#ifndef INFINI_OPS_LINKED_TVM_FFI_MOORE_SPARSE_ATTENTION_MATE_H_
#define INFINI_OPS_LINKED_TVM_FFI_MOORE_SPARSE_ATTENTION_MATE_H_

#include <memory>
#include <mutex>

#include "base/sparse_attention.h"

namespace infini::ops {
template <>
class Operator<SparseAttention, Device::Type::kMoore, 16>
    : public SparseAttention {
 public:
  static bool supports(const Tensor q, const Tensor kv, const Tensor indices,
                       const Tensor topk_length, const Tensor sink,
                       const double, const Tensor out);

  Operator(const Tensor q, const Tensor kv, const Tensor indices,
           const Tensor topk_length, const Tensor sink, const double scale,
           Tensor out);
  ~Operator() override;
  std::size_t workspace_size_in_bytes() const override;
  void operator()(const Tensor q, const Tensor kv, const Tensor indices,
                  const Tensor topk_length, const Tensor sink,
                  const double scale, Tensor out) const override;

 private:
  struct MateState;
  mutable std::unique_ptr<MateState> state_;
  mutable std::mutex mutex_;
};
}  // namespace infini::ops
#endif
