#ifndef INFINI_OPS_ILUVATAR_RMS_NORM_KERNEL_H_
#define INFINI_OPS_ILUVATAR_RMS_NORM_KERNEL_H_

#include <cstdint>
#include <type_traits>
#include <utility>

#include "native/cuda/iluvatar/caster.cuh"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/iluvatar/runtime_utils.h"
#include "native/cuda/ops/rms_norm/kernel.h"

namespace infini::ops {

namespace iluvatar_rms {

struct alignas(16) Pack {
  __nv_bfloat16 x[8];
};

// Match the CoreX 2048-thread CUB tree. For 4096 elements the first
// accumulation pairs values half a row apart, before reducing nearby pairs.
template <int Width>
static __global__ void NormalizeRow(const Pack* input, const Pack* weight,
                                    Pack* output, float epsilon) {
  constexpr int groups = Width == 4096 ? 2 : 1;
  constexpr int threads = Width / (8 * groups);
  constexpr int partials = threads / 8;
  const int lane = threadIdx.x;
  const size_t base = size_t(blockIdx.x) * (Width / 8) + lane;
  float values[groups][8];
  float squares[8] = {};
#pragma unroll
  for (int g = 0; g < groups; ++g) {
    const Pack v = input[base + g * threads];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float a = __bfloat162float(v.x[i]);
      values[g][i] = a;
      squares[i] = fmaf(a, a, squares[i]);
    }
  }
#pragma unroll
  for (int stride = 1; stride < 8; stride *= 2) {
#pragma unroll
    for (int i = 0; i < 8; i += 2 * stride) squares[i] += squares[i + stride];
  }
  float sum = squares[0];
#pragma unroll
  for (int bit = 1; bit < 8; bit *= 2)
    sum += __shfl_xor_sync(0xffffffffu, sum, bit, 64);
  __shared__ float partial[partials];
  if (lane % 8 == 0) partial[lane / 8] = sum;
  __syncthreads();
  float total = partial[0];
#pragma unroll
  for (int i = 1; i < partials; ++i) total += partial[i];
  const float inv = rsqrtf(total / Width + epsilon);
#pragma unroll
  for (int g = 0; g < groups; ++g) {
    const Pack w = weight[lane + g * threads];
    Pack out;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      out.x[i] =
          __float2bfloat16(values[g][i] * __bfloat162float(w.x[i]) * inv);
    output[base + g * threads] = out;
  }
}
}  // namespace iluvatar_rms

template <>
class Operator<RmsNorm, Device::Type::kIluvatar>
    : public CudaRmsNorm<Runtime<Device::Type::kIluvatar>> {
 public:
  using CudaRmsNorm<Runtime<Device::Type::kIluvatar>>::CudaRmsNorm;

  void operator()(const Tensor input, const Tensor weight, float eps,
                  Tensor out) const override {
    using namespace iluvatar_rms;
    const auto aligned = [](const Tensor& t) {
      return t.dtype() == DataType::kBFloat16 && t.IsContiguous() &&
             reinterpret_cast<uintptr_t>(t.data()) % alignof(Pack) == 0;
    };
    if (input.ndim() == 2 && input.size(0) && input.size(0) <= INT32_MAX &&
        input.shape() == out.shape() && weight.numel() == input.size(1) &&
        aligned(input) && aligned(weight) && aligned(out) &&
        CUB_PTX_WARP_THREADS == 64 &&
        DevicePropertyCache::GetCurrentDeviceProps().warpSize == 64 &&
        RuntimeUtils<Device::Type::kIluvatar>::GetOptimalBlockSize() == 2048) {
      const auto launch = [&](auto width) {
        constexpr int dim = decltype(width)::value;
        constexpr int threads = dim == 4096 ? 256 : dim / 8;
        NormalizeRow<dim>
            <<<input.size(0), threads, 0, static_cast<cudaStream_t>(stream_)>>>(
                static_cast<const Pack*>(input.data()),
                static_cast<const Pack*>(weight.data()),
                static_cast<Pack*>(out.data()), eps);
      };
      if (input.size(1) == 512)
        return launch(std::integral_constant<int, 512>{});
      if (input.size(1) == 1024)
        return launch(std::integral_constant<int, 1024>{});
      if (input.size(0) >= 64) {
        if (input.size(1) == 2048)
          return launch(std::integral_constant<int, 2048>{});
        if (input.size(1) == 4096)
          return launch(std::integral_constant<int, 4096>{});
      }
    }
    CudaRmsNorm<Runtime<Device::Type::kIluvatar>>::operator()(input, weight,
                                                              eps, out);
  }

  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
