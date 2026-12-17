#ifndef INFINI_OPS_MOORE_FP8_MQA_QUERY_INFINILM_KERNEL_H_
#define INFINI_OPS_MOORE_FP8_MQA_QUERY_INFINILM_KERNEL_H_

#include "base/fp8_mqa_query_infinilm.h"
#include "kernel.cuh"

namespace infini::ops {

template <>
class Operator<Fp8MqaQueryInfinilm, Device::Type::kMoore>
    : public Fp8MqaQueryInfinilm {
 public:
  using Fp8MqaQueryInfinilm::Fp8MqaQueryInfinilm;

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor positions,
                  const Tensor cache, const Tensor projection,
                  const Tensor factors, const int64_t batch, Tensor query,
                  Tensor weights) const override {
    if (!query.numel()) return;
    const dim3 grid(query.size(0) / batch, batch, (query.size(1) + 3) / 4);
    moore_fp8_mqa_query_detail::
        Prepare<<<grid, 128, 0, static_cast<musaStream_t>(stream_)>>>(
            static_cast<const __mt_bfloat16*>(input.data()),
            static_cast<const int64_t*>(positions.data()),
            static_cast<const float*>(cache.data()),
            static_cast<const float*>(projection.data()),
            static_cast<const float*>(factors.data()), input.size(0) / batch,
            input.size(1), cache.size(1), projection.stride(0),
            static_cast<uint8_t*>(query.data()),
            static_cast<float*>(weights.data()));
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess);
  }
};

}  // namespace infini::ops
#endif
