#ifndef INFINI_OPS_LINKED_TVM_FFI_MOORE_FP8_MQA_LOGITS_MATE_H_
#define INFINI_OPS_LINKED_TVM_FFI_MOORE_FP8_MQA_LOGITS_MATE_H_

#include <memory>
#include <mutex>

#include "base/fp8_mqa_logits.h"

namespace infini::ops {
template <>
class Operator<Fp8MqaLogits, Device::Type::kMoore, 16> : public Fp8MqaLogits {
 public:
  bool capture_safe() const override { return true; }
  static bool supports(const Tensor q, const Tensor kv, const Tensor kv_scale,
                       const Tensor weights, const Tensor start,
                       const Tensor end, const bool clean_logits,
                       const int64_t max_seqlen_k, const Tensor out) {
    return q.ndim() == 3 && (q.size(1) == 32 || q.size(1) == 64) &&
           q.size(2) == 128 &&
           (max_seqlen_k <= 0 ||
            (!clean_logits && static_cast<size_t>(max_seqlen_k) <= kv.size(0)));
  }

  Operator(const Tensor q, const Tensor kv, const Tensor kv_scale,
           const Tensor weights, const Tensor start, const Tensor end,
           const bool clean_logits, const int64_t max_seqlen_k, Tensor out);

  ~Operator() override;

  size_t workspace_size_in_bytes() const override;

  void operator()(const Tensor q, const Tensor kv, const Tensor kv_scale,
                  const Tensor weights, const Tensor start, const Tensor end,
                  const bool clean_logits, const int64_t max_seqlen_k,
                  Tensor out) const override;

 private:
  struct MateState;
  mutable std::unique_ptr<MateState> state_;
  mutable std::mutex mutex_;
};
}  // namespace infini::ops
#endif
