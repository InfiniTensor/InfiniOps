#ifndef INFINI_OPS_NVIDIA_FUSED_ADD_RMS_NORM_KERNEL_H_
#define INFINI_OPS_NVIDIA_FUSED_ADD_RMS_NORM_KERNEL_H_

#include <cstdint>
#include <type_traits>

#include "native/cuda/nvidia/ops/fused_add_rms_norm/kernel.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/fused_add_rms_norm/kernel.h"

namespace infini::ops {

namespace nvidia_fused_rms_detail {

template <int N>
using Int = std::integral_constant<int, N>;

template <class T>
bool TryLaunch(Tensor input, Tensor residual, const void* weight, int64_t dim,
               int64_t xs, int64_t rs, size_t rows, float eps,
               cudaStream_t stream) {
  constexpr int width = Pack<T>::kWidth;
  const auto addresses = reinterpret_cast<uintptr_t>(input.data()) |
                         reinterpret_cast<uintptr_t>(residual.data()) |
                         reinterpret_cast<uintptr_t>(weight);
  if ((addresses % alignof(Pack<T>)) || dim % width || xs % width ||
      rs % width || dim > 1024 * 4 * width)
    return false;
  const int n = dim / width;
  auto launch = [&](auto block, auto tiles) {
    constexpr int threads = decltype(block)::value,
                  packs = decltype(tiles)::value;
    auto dispatch = [&](auto full) {
      FusedAddRmsNormVec<T, threads, packs, decltype(full)::value>
          <<<rows, threads, 0, stream>>>(
              static_cast<Pack<T>*>(input.data()), xs / width,
              static_cast<Pack<T>*>(residual.data()), rs / width,
              static_cast<const Pack<T>*>(weight), n, eps);
    };
    if (n == threads * packs)
      dispatch(std::true_type{});
    else
      dispatch(std::false_type{});
  };
  if (n <= 128)
    launch(Int<128>{}, Int<1>{});
  else if (n <= 256)
    launch(Int<256>{}, Int<1>{});
  else if (n <= 512)
    launch(Int<512>{}, Int<1>{});
  else if (n <= 1024)
    launch(Int<1024>{}, Int<1>{});
  else if (n <= 2048)
    launch(Int<1024>{}, Int<2>{});
  else
    launch(Int<1024>{}, Int<4>{});
  return true;
}

}  // namespace nvidia_fused_rms_detail

template <>
class Operator<FusedAddRmsNorm, Device::Type::kNvidia>
    : public CudaFusedAddRmsNorm<Runtime<Device::Type::kNvidia>> {
 public:
  using Base = CudaFusedAddRmsNorm<Runtime<Device::Type::kNvidia>>;
  using Base::Base;
  bool capture_safe() const override { return true; }

  void operator()(Tensor input, Tensor residual,
                  const std::optional<Tensor> weight,
                  float eps) const override {
    using namespace nvidia_fused_rms_detail;
    if (!num_tokens_) return;
    const auto xs = input_strides_[input_strides_.size() - 2];
    const auto rs = residual_strides_[residual_strides_.size() - 2];
    const auto* w = weight ? weight->data() : nullptr;
    const auto stream = static_cast<cudaStream_t>(stream_);
    switch (input.dtype()) {
      case DataType::kBFloat16:
        if (TryLaunch<__nv_bfloat16>(input, residual, w, dim_, xs, rs,
                                     num_tokens_, eps, stream))
          return;
        break;
      case DataType::kFloat16:
        if (TryLaunch<half>(input, residual, w, dim_, xs, rs, num_tokens_, eps,
                            stream))
          return;
        break;
      case DataType::kFloat32:
        if (TryLaunch<float>(input, residual, w, dim_, xs, rs, num_tokens_, eps,
                             stream))
          return;
        break;
      default:
        break;
    }
    Base::operator()(input, residual, weight, eps);
  }
};

}  // namespace infini::ops

#endif
