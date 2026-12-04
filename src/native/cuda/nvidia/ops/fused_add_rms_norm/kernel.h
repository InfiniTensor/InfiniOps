#ifndef INFINI_OPS_NVIDIA_FUSED_ADD_RMS_NORM_KERNEL_H_
#define INFINI_OPS_NVIDIA_FUSED_ADD_RMS_NORM_KERNEL_H_

#include <cstdint>
#include <type_traits>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/fused_add_rms_norm/kernel.h"

namespace infini::ops {

namespace nvidia_fused_rms_detail {

template <class T>
struct alignas(16) Pack {
  static constexpr int kWidth = 16 / sizeof(T);
  T v[kWidth];
};

// A block owns one row. Keep the rounded residual in registers through the
// reduction; only valid vectors contribute, including in a partial last tile.
template <class T, int kThreads, int kPacks, bool kFull>
__global__ __launch_bounds__(kThreads) void FusedAddRmsNormVec(
    Pack<T>* input, int64_t input_pitch, Pack<T>* residual,
    int64_t residual_pitch, const Pack<T>* weight, int num_packs, float eps) {
  using Cast = Caster<Device::Type::kNvidia>;
  constexpr int width = Pack<T>::kWidth;
  if constexpr (kFull) num_packs = kThreads * kPacks;
  input += blockIdx.x * input_pitch;
  residual += blockIdx.x * residual_pitch;
  float values[kPacks][width];
  float squares = 0;
#pragma unroll
  for (int j = 0; j < kPacks; ++j) {
    const int p = threadIdx.x + j * kThreads;
    if (!kFull && p >= num_packs) continue;
    const auto x = input[p];
    auto r = residual[p];
#pragma unroll
    for (int i = 0; i < width; ++i) {
      r.v[i] =
          Cast::Cast<T>(Cast::Cast<float>(x.v[i]) + Cast::Cast<float>(r.v[i]));
      values[j][i] = Cast::Cast<float>(r.v[i]);
      squares += values[j][i] * values[j][i];
    }
    residual[p] = r;
  }

  using Reduce = cub::BlockReduce<float, kThreads>;
  __shared__ typename Reduce::TempStorage tmp;
  __shared__ float inv_rms;
  const float total = Reduce(tmp).Sum(squares);
  if (!threadIdx.x) inv_rms = rsqrtf(total / (width * num_packs) + eps);
  __syncthreads();
#pragma unroll
  for (int j = 0; j < kPacks; ++j) {
    const int p = threadIdx.x + j * kThreads;
    if (!kFull && p >= num_packs) continue;
    Pack<T> x, w;
    if (weight) w = weight[p];
#pragma unroll
    for (int i = 0; i < width; ++i) {
      float y = values[j][i] * inv_rms;
      if (weight) y *= Cast::Cast<float>(w.v[i]);
      x.v[i] = Cast::Cast<T>(y);
    }
    input[p] = x;
  }
}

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
