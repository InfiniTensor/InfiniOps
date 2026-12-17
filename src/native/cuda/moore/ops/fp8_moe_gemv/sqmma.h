#ifndef INFINI_OPS_MOORE_FP8_MOE_GEMV_SQMMA_H_
#define INFINI_OPS_MOORE_FP8_MOE_GEMV_SQMMA_H_

#include "base/fp8_moe_gemv.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/moore/runtime_.h"
#include "sqmma.cuh"

namespace infini::ops {
// Small-M routed matrix implementation with the same unpadded I/O contract.
template <>
class Operator<Fp8MoeGemv, Device::Type::kMoore, 1> : public Fp8MoeGemv {
 public:
  static bool supports(const Tensor, const Tensor b, const Tensor, const Tensor,
                       const Tensor, const Tensor) {
    return b.size(0) <= 256;
  }

  Operator(const Tensor a, const Tensor b, const Tensor a_scale,
           const Tensor b_scale, const Tensor ids, Tensor out);
  bool capture_safe() const override { return true; }
  void operator()(const Tensor a, const Tensor b, const Tensor a_scale,
                  const Tensor b_scale, const Tensor ids,
                  Tensor out) const override {
    if (!ids.numel()) return;
    const auto stream = static_cast<musaStream_t>(stream_);
    const auto route_ids = static_cast<const int32_t*>(ids.data());
    moore_fp8_moe_sqmma_detail::CountAndPrefix<<<1, 256, 0, stream>>>(
        route_ids, ids.numel(), sorted_, rows_, experts_, total_, b.size(0));
    moore_fp8_moe_sqmma_detail::
        RoutedSqmma<<<rows_ / 16 * (b.size(1) / 64), 128, 0, stream>>>(
            static_cast<const uint8_t*>(a.data()),
            static_cast<const uint8_t*>(b.data()),
            static_cast<const float*>(a_scale.data()),
            static_cast<const float*>(b_scale.data()), sorted_, experts_,
            total_, static_cast<__mt_bfloat16*>(out.data()), b.size(1),
            b.size(2), ids.numel(), a.size(0) == ids.size(0) ? ids.size(1) : 1);
    const auto status = musaGetLastError();
    assert(status == musaSuccess);
  }

 private:
  size_t rows_;
  CudaDeviceBuffer<Runtime<Device::Type::kMoore>> buffer_;
  int32_t* sorted_;
  int32_t* experts_;
  int32_t* total_;
};
}  // namespace infini::ops
#endif
