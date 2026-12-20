#ifndef INFINI_OPS_MOORE_FUSED_ADD_RMS_NORM_KERNEL_H_
#define INFINI_OPS_MOORE_FUSED_ADD_RMS_NORM_KERNEL_H_

#include <type_traits>
#include <utility>

// clang-format off
#include <musa_runtime.h>
// clang-format on

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/fused_add_rms_norm/kernel.h"
#include "kernel.cuh"

namespace infini::ops {

template <>
class Operator<FusedAddRmsNorm, Device::Type::kMoore>
    : public CudaFusedAddRmsNorm<Runtime<Device::Type::kMoore>> {
 public:
  bool capture_safe() const override { return true; }
  using CudaFusedAddRmsNorm<Runtime<Device::Type::kMoore>>::CudaFusedAddRmsNorm;

  void operator()(Tensor input, Tensor residual,
                  const std::optional<Tensor> weight, float epsilon) const override {
    using namespace moore_fused_add_rms_norm_detail;
    if (input.dtype()==DataType::kBFloat16 && dim_==4096 && weight &&
        weight->dtype()==DataType::kBFloat16 && num_tokens_ && num_tokens_<=65535 &&
        RuntimeUtils<Device::Type::kMoore>::GetOptimalBlockSize()==kThreads){
      // Keep unaligned rows on the scalar path. Packed loads
      // retain the same 1024 logical reduction lanes for large batches.
      if (input.stride(-2) % kValuesPerThread == 0 &&
          residual.stride(-2) % kValuesPerThread == 0 &&
          reinterpret_cast<uintptr_t>(input.data()) % alignof(ResidualPack) == 0 &&
          reinterpret_cast<uintptr_t>(residual.data()) % alignof(ResidualPack) == 0 &&
          reinterpret_cast<uintptr_t>(weight->data()) % alignof(ResidualPack) == 0) {
        auto launch = [&](auto block) {
          constexpr int threads = decltype(block)::value;
          RetainResidualBFloat16<4096, threads>
              <<<static_cast<unsigned>(num_tokens_), threads, 0, static_cast<musaStream_t>(stream_)>>>(
                  static_cast<ResidualPack*>(input.data()), input.stride(-2) / kValuesPerThread,
                  static_cast<ResidualPack*>(residual.data()), residual.stride(-2) / kValuesPerThread,
                  static_cast<const ResidualPack*>(weight->data()), epsilon_);
        };
        if (num_tokens_ < 256) {
          launch(std::integral_constant<int, 512>{});
        } else {
          launch(std::integral_constant<int, 256>{});
        }
        return;
      }
      Decode4096<<<static_cast<unsigned>(num_tokens_),kThreads,0,static_cast<musaStream_t>(stream_)>>>(
        static_cast<__mt_bfloat16*>(input.data()),input.stride(-2),
        static_cast<__mt_bfloat16*>(residual.data()),residual.stride(-2),
        static_cast<const __mt_bfloat16*>(weight->data()),epsilon_);
      return;
    }
    if (input.dtype() == DataType::kBFloat16 && dim_ == kHiddenSize &&
        num_tokens_ <= 16 && weight &&
        RuntimeUtils<Device::Type::kMoore>::GetOptimalBlockSize() == kThreads) {
      auto* x = static_cast<__mt_bfloat16*>(input.data());
      auto* r = static_cast<__mt_bfloat16*>(residual.data());
      const auto* w = static_cast<const __mt_bfloat16*>(weight->data());
      const auto rows = static_cast<uint32_t>(num_tokens_);
      const auto stream = static_cast<musaStream_t>(stream_);
      const auto x_stride = input_strides_[input_strides_.size() - 2];
      const auto r_stride = residual_strides_[residual_strides_.size() - 2];
      const bool weight_aligned =
          reinterpret_cast<uintptr_t>(w) % alignof(ResidualPack) == 0;
      if (weight_aligned && x_stride % kValuesPerThread == 0 &&
          r_stride % kValuesPerThread == 0 &&
          reinterpret_cast<uintptr_t>(x) % alignof(ResidualPack) == 0 &&
          reinterpret_cast<uintptr_t>(r) % alignof(ResidualPack) == 0) {
        RetainResidualBFloat16DecodeVector<<<rows, kThreads, 0, stream>>>(
            reinterpret_cast<ResidualPack*>(x), x_stride / kValuesPerThread,
            reinterpret_cast<ResidualPack*>(r), r_stride / kValuesPerThread,
            reinterpret_cast<const ResidualPack*>(w), epsilon_);
      } else if (weight_aligned) {
        RetainResidualBFloat16Decode<true><<<rows, kThreads, 0, stream>>>(
            x, x_stride, r, r_stride, w, epsilon_);
      } else {
        RetainResidualBFloat16Decode<false><<<rows, kThreads, 0, stream>>>(
            x, x_stride, r, r_stride, w, epsilon_);
      }
      return;
    }
    if (input.dtype() == DataType::kBFloat16 && dim_ == kHiddenSize &&
        num_tokens_ >= 256 && weight &&
        input.stride(-2) % kValuesPerThread == 0 && residual.stride(-2) % kValuesPerThread == 0 &&
        reinterpret_cast<uintptr_t>(input.data()) % alignof(ResidualPack) == 0 &&
        reinterpret_cast<uintptr_t>(residual.data()) % alignof(ResidualPack) == 0 &&
        reinterpret_cast<uintptr_t>(weight->data()) % alignof(ResidualPack) == 0 &&
        RuntimeUtils<Device::Type::kMoore>::GetOptimalBlockSize() == kThreads) {
      RetainResidualBFloat16<kHiddenSize, kPrefillThreads><<<static_cast<uint32_t>(num_tokens_), kPrefillThreads, 0,
                              static_cast<musaStream_t>(stream_)>>>(
          static_cast<ResidualPack*>(input.data()), input.stride(-2) / kValuesPerThread,
          static_cast<ResidualPack*>(residual.data()), residual.stride(-2) / kValuesPerThread,
          static_cast<const ResidualPack*>(weight->data()), epsilon_);
      return;
    }
    CudaFusedAddRmsNorm<Runtime<Device::Type::kMoore>>::operator()(
        input, residual, weight, epsilon);
  }
};

}  // namespace infini::ops

#endif
