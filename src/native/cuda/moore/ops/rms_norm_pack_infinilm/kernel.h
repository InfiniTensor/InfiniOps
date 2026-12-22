#ifndef INFINI_OPS_MOORE_RMS_NORM_PACK_INFINILM_KERNEL_H_
#define INFINI_OPS_MOORE_RMS_NORM_PACK_INFINILM_KERNEL_H_
#include "base/rms_norm_pack_infinilm.h"
#include "kernel.cuh"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/runtime_utils.h"
namespace infini::ops {
template <>
class Operator<RmsNormPackInfinilm, Device::Type::kMoore>
    : public RmsNormPackInfinilm {
 public:
  using RmsNormPackInfinilm::RmsNormPackInfinilm;
  bool capture_safe() const override { return true; }
  void operator()(const Tensor input, const Tensor weight, float eps,
                  Tensor packed, Tensor scales) const override {
    if (!input.numel()) return;
    // Match CudaRmsNorm for the small decode rows accepted by this operator.
    const int threads = std::min(
        1024, RuntimeUtils<Device::Type::kMoore>::GetOptimalBlockSize());
    using namespace moore_rms_norm_pack_detail;
    auto kernel = threads == 1024  ? PackQuery<1024>
                  : threads == 512 ? PackQuery<512>
                  : threads == 256 ? PackQuery<256>
                                   : PackQuery<128>;
    kernel<<<input.size(0), threads, 0, static_cast<musaStream_t>(stream_)>>>(
        static_cast<const __mt_bfloat16*>(input.data()), input.stride(0),
        static_cast<const __mt_bfloat16*>(weight.data()), eps,
        static_cast<uint8_t*>(packed.data()),
        static_cast<float*>(scales.data()));
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess);
  }
};
}  // namespace infini::ops
#endif
