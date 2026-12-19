#ifndef INFINI_OPS_MOORE_RMS_NORM_ROTARY_INFINILM_KERNEL_H_
#define INFINI_OPS_MOORE_RMS_NORM_ROTARY_INFINILM_KERNEL_H_

#include "base/rms_norm_rotary_infinilm.h"
#include "kernel.cuh"

namespace infini::ops {

template <>
class Operator<RmsNormRotaryInfinilm, Device::Type::kMoore>
    : public RmsNormRotaryInfinilm {
 public:
  using RmsNormRotaryInfinilm::RmsNormRotaryInfinilm;

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor weight,
                  const Tensor positions, const Tensor cache, float eps,
                  Tensor out) const override {
    if (!input.numel()) return;
    using moore_rms_norm_rotary_detail::Normalize;
    const auto launch = [&](auto kernel, auto* data, int threads) {
      kernel<<<input.size(0), threads, 0, static_cast<musaStream_t>(stream_)>>>(
          data, static_cast<decltype(data)>(weight.data()),
          static_cast<const int64_t*>(positions.data()),
          static_cast<const float*>(cache.data()), cache.size(1), eps,
          static_cast<__mt_bfloat16*>(out.data()));
    };
    if (input.dtype() == DataType::kFloat32) {
      launch(Normalize<float, 128, 128>,
             static_cast<const float*>(input.data()), 128);
    } else {
      const auto* data = static_cast<const __mt_bfloat16*>(input.data());
      if (input.size(0) < 64)
        launch(Normalize<__mt_bfloat16, 512, 512>, data, 512);
      else
        launch(Normalize<__mt_bfloat16, 512, 256>, data, 256);
    }
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess);
  }
};

}  // namespace infini::ops
#endif
