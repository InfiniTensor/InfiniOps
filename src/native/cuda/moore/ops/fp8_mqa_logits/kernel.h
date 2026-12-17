#ifndef INFINI_OPS_MOORE_FP8_MQA_LOGITS_KERNEL_H_
#define INFINI_OPS_MOORE_FP8_MQA_LOGITS_KERNEL_H_

#include <musa_runtime.h>

#include <algorithm>

#include "base/fp8_mqa_logits.h"
#include "kernel.cuh"

namespace infini::ops {

template <>
class Operator<Fp8MqaLogits, Device::Type::kMoore> : public Fp8MqaLogits {
 public:
  static bool supports(const Tensor q, const Tensor kv, const Tensor kv_scale,
                       const Tensor weights, const Tensor start,
                       const Tensor end, const bool clean_logits,
                       const int64_t max_seqlen_k, const Tensor out) {
    return q.ndim() == 3 && q.size(1) > 0 && q.size(1) <= 16 &&
           q.size(2) == 128 &&
           (max_seqlen_k <= 0 ||
            (!clean_logits && static_cast<size_t>(max_seqlen_k) <= kv.size(0)));
  }
  Operator(const Tensor q, const Tensor kv, const Tensor kv_scale,
           const Tensor weights, const Tensor start, const Tensor end,
           const bool clean_logits, const int64_t max_seqlen_k, Tensor out)
      : Fp8MqaLogits(q, kv, kv_scale, weights, start, end, clean_logits,
                     max_seqlen_k, out) {
    assert(supports(q, kv, kv_scale, weights, start, end, clean_logits,
                    max_seqlen_k, out));
  }
  void operator()(const Tensor q, const Tensor kv, const Tensor kv_scale,
                  const Tensor weights, const Tensor start, const Tensor end,
                  const bool clean_logits, const int64_t max_seqlen_k,
                  Tensor out) const override {
    if (!q.size(0) || !kv.size(0)) return;
    const dim3 grid(std::min<size_t>((out.size(1) + 127) / 128, 65535),
                    q.size(0));
    moore_fp8_mqa_logits_detail::
        Logits<<<grid, 128, 0, static_cast<musaStream_t>(stream_)>>>(
            static_cast<const uint8_t*>(q.data()),
            static_cast<const uint8_t*>(kv.data()),
            static_cast<const float*>(kv_scale.data()),
            static_cast<const float*>(weights.data()),
            static_cast<const int32_t*>(start.data()),
            static_cast<const int32_t*>(end.data()), q.size(1), kv.size(0),
            out.size(1), max_seqlen_k > 0, clean_logits, out.stride(0),
            static_cast<float*>(out.data()));
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess && "Native Fp8MqaLogits launch failed.");
  }
};
}  // namespace infini::ops
#endif
