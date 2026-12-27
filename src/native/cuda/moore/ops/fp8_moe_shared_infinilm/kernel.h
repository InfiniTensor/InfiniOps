#ifndef INFINI_OPS_MOORE_FP8_MOE_SHARED_INFINILM_KERNEL_H_
#define INFINI_OPS_MOORE_FP8_MOE_SHARED_INFINILM_KERNEL_H_

#include "base/fp8_moe_shared_infinilm.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/moore/ops/fp8_moe_gemv/sqmma.cuh"
#include "native/cuda/moore/ops/moe_silu_and_mul_quant/kernel.cuh"
#include "native/cuda/moore/runtime_.h"

namespace infini::ops {

template <>
class Operator<Fp8MoeSharedInfinilm, Device::Type::kMoore>
    : public Fp8MoeSharedInfinilm {
 public:
  Operator(const Tensor x, const Tensor xs, const Tensor ids,
           const Tensor weights, const Tensor up, const Tensor us,
           const Tensor down, const Tensor ds, const Tensor shared_up,
           const Tensor shared_us, const Tensor shared_down,
           const Tensor shared_ds, const float limit, Tensor out)
      : Fp8MoeSharedInfinilm(x, xs, ids, weights, up, us, down, ds, shared_up,
                             shared_us, shared_down, shared_ds, limit, out) {
    assert(up.size(0) <= 256);
    const bool split = x.size(0) == 4 && ids.size(1) == 6 &&
                       x.size(1) == 4096 && down.size(2) == 256;
    const auto elements = out.size(0) * down.size(2);
    tiles_ =
        (std::min(ids.numel() + up.size(0) * 15, ids.numel() * 16) + 15) / 16;
    // Each tile has 16 sorted indices and one expert ID, plus a global count.
    const auto routing = tiles_ * 17 + 1;
    const auto workspace = split ? 28 * 32 * 512 * sizeof(float) : 0;
    auto* storage =
        buffer_.Allocate(workspace + elements * 5 + routing * sizeof(int32_t) +
                         (elements / 128) * sizeof(float));
    if (split) products_ = reinterpret_cast<float*>(storage);
    gate_ = reinterpret_cast<__mt_bfloat16*>(
        reinterpret_cast<uint8_t*>(storage) + workspace);
    intermediate_ = reinterpret_cast<uint8_t*>(gate_ + 2 * elements);
    // Keep the `int4` stores in `CountAndPrefix` aligned even for odd token
    // counts.
    sorted_ = reinterpret_cast<int32_t*>(intermediate_ + elements);
    scales_ = reinterpret_cast<float*>(sorted_ + routing);
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor x, const Tensor xs, const Tensor ids,
                  const Tensor weights, const Tensor up, const Tensor us,
                  const Tensor down, const Tensor ds, const Tensor shared_up,
                  const Tensor shared_us, const Tensor shared_down,
                  const Tensor shared_ds, const float limit,
                  Tensor out) const override {
    if (!x.size(0)) return;
    using namespace moore_fp8_moe_sqmma_detail;
    const auto stream = static_cast<musaStream_t>(stream_);
    const int tokens = x.size(0), routes = ids.numel();
    const int hidden = x.size(1), mid = down.size(2);
    const int tiles = tiles_ + (tokens + 15) / 16;
    auto* experts = sorted_ + tiles_ * 16;
    auto* total = experts + tiles_;
    if (products_) {
      // Reserve one slot per route, even when the expert count is small.
      const int direct_blocks = (routes + 1) * 64;
      const auto* routes_ptr = static_cast<const int32_t*>(ids.data());
      DirectGateProducts<<<direct_blocks, 128, 0, stream>>>(
          static_cast<const uint8_t*>(x.data()),
          static_cast<const uint8_t*>(up.data()), routes_ptr,
          static_cast<const uint8_t*>(shared_up.data()), products_);
      moore_moe_silu_and_mul_quant_detail::
          FinishGateActivated<<<56, 256, 0, stream>>>(
              products_, static_cast<const float*>(xs.data()),
              static_cast<const float*>(us.data()),
              static_cast<const float*>(shared_us.data()), routes_ptr,
              static_cast<const float*>(weights.data()), limit, intermediate_,
              scales_);
      DirectDown<<<direct_blocks, 128, 0, stream>>>(
          intermediate_, static_cast<const uint8_t*>(down.data()), scales_,
          static_cast<const float*>(ds.data()), routes_ptr,
          static_cast<const uint8_t*>(shared_down.data()),
          static_cast<const float*>(shared_ds.data()),
          static_cast<__mt_bfloat16*>(out.data()));
      [[maybe_unused]] const auto status = musaGetLastError();
      assert(status == musaSuccess);
      return;
    }
    CountAndPrefix<<<1, 256, 0, stream>>>(
        static_cast<const int32_t*>(ids.data()), routes, sorted_, tiles_ * 16,
        experts, total, up.size(0));
    RoutedSqmma<<<tiles * (2 * mid / 64), 128, 0, stream>>>(
        static_cast<const uint8_t*>(x.data()),
        static_cast<const uint8_t*>(up.data()),
        static_cast<const float*>(xs.data()),
        static_cast<const float*>(us.data()), sorted_, experts, total, gate_,
        2 * mid, hidden, routes, ids.size(1), tokens,
        static_cast<const uint8_t*>(shared_up.data()),
        static_cast<const float*>(shared_us.data()));
    if (mid == 256 && tokens <= 80) {
      moore_moe_silu_and_mul_quant_detail::
          QuantizeDense256<<<(out.size(0) * 2 + 7) / 8, 256, 0, stream>>>(
              gate_, static_cast<const float*>(weights.data()), routes,
              out.size(0), limit, intermediate_, scales_);
    } else {
      moore_moe_silu_and_mul_quant_detail::
          Quantize<<<dim3((out.size(0) + 7) / 8, mid / 128), 256, 0, stream>>>(
              gate_, static_cast<const float*>(weights.data()), nullptr,
              nullptr, routes, out.size(0), mid, limit, intermediate_, scales_);
    }
    RoutedSqmma<<<tiles*(hidden / 64), 128, 0, stream>>>(
        intermediate_, static_cast<const uint8_t*>(down.data()), scales_,
        static_cast<const float*>(ds.data()), sorted_, experts, total,
        static_cast<__mt_bfloat16*>(out.data()), hidden, mid, routes, 1, tokens,
        static_cast<const uint8_t*>(shared_down.data()),
        static_cast<const float*>(shared_ds.data()), routes);
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess);
  }

 private:
  CudaDeviceBuffer<Runtime<Device::Type::kMoore>> buffer_;

  int tiles_;

  __mt_bfloat16* gate_;

  uint8_t* intermediate_;

  int32_t* sorted_;

  float* products_{nullptr};
  float* scales_;
};

}  // namespace infini::ops
#endif
