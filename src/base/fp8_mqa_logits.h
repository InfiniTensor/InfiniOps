#ifndef INFINI_OPS_BASE_FP8_MQA_LOGITS_H_
#define INFINI_OPS_BASE_FP8_MQA_LOGITS_H_

#include <cassert>

#include "operator.h"

namespace infini::ops {
// Byte-backed E4M3 q[T,H,128], kv[N,128], F32 weights[T,H] (Q scales
// already folded), kv_scale[N], and I32 per-row [start,end) ranges.
// Output is F32[T,N], or F32[T,max_seqlen_k] with columns relative to each
// row's start when max_seqlen_k is positive. In full mode, clean_logits
// fills positions outside the ranges with -infinity.
class Fp8MqaLogits : public Operator<Fp8MqaLogits> {
 public:
  static constexpr bool kAutomaticDefault = true;

  Fp8MqaLogits(const Tensor q, const Tensor kv, const Tensor kv_scale,
               const Tensor weights, const Tensor start, const Tensor end,
               const bool clean_logits, const int64_t max_seqlen_k,
               Tensor out) {
    assert(q.ndim() == 3 && kv.ndim() == 2 && q.size(2) == kv.size(1));
    assert((weights.shape() == Tensor::Shape{q.size(0), q.size(1)}));
    assert((kv_scale.shape() == Tensor::Shape{kv.size(0)}));
    assert((start.shape() == Tensor::Shape{q.size(0)}));
    assert(end.shape() == start.shape());
    assert(max_seqlen_k <= 0 ||
           (!clean_logits && static_cast<size_t>(max_seqlen_k) <= kv.size(0)));
    const auto width =
        max_seqlen_k > 0 ? static_cast<size_t>(max_seqlen_k) : kv.size(0);
    assert((out.shape() == Tensor::Shape{q.size(0), width}));
    assert(q.dtype() == DataType::kUInt8 && kv.dtype() == DataType::kUInt8);
    assert(kv_scale.dtype() == DataType::kFloat32 &&
           weights.dtype() == DataType::kFloat32 &&
           out.dtype() == DataType::kFloat32);
    assert(start.dtype() == DataType::kInt32 &&
           end.dtype() == DataType::kInt32);
    for (const auto tensor : {q, kv, kv_scale, weights, start, end, out}) {
      assert(tensor.device() == q.device());
      assert(!tensor.numel() || tensor.IsContiguous());
    }
  }
  virtual void operator()(const Tensor q, const Tensor kv,
                          const Tensor kv_scale, const Tensor weights,
                          const Tensor start, const Tensor end,
                          bool clean_logits, int64_t max_seqlen_k,
                          Tensor out) const = 0;
};
}  // namespace infini::ops
#endif
