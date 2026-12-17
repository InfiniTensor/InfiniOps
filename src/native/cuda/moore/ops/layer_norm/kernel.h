#pragma once

#include <musa_runtime.h>

#include <cub/block/block_reduce.cuh>

#include "base/layer_norm.h"
#include "native/cuda/moore/caster.cuh"

namespace infini::ops {
namespace moore_layer_norm_detail {
template <typename T>
__global__ void Normalize(const T* input, const T* weight, const T* bias,
                          T* out, size_t dim, float eps) {
  using Reduce = cub::BlockReduce<float, 256>;
  __shared__ typename Reduce::TempStorage storage;
  __shared__ float mean, inverse_std;
  const size_t base = static_cast<size_t>(blockIdx.x) * dim;
  float sum = 0;
  for (size_t i = threadIdx.x; i < dim; i += blockDim.x)
    sum += Caster<Device::Type::kMoore>::Cast<float>(input[base + i]);
  sum = Reduce(storage).Sum(sum);
  if (threadIdx.x == 0) mean = sum / dim;
  __syncthreads();

  float variance = 0;
  for (size_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float centered =
        Caster<Device::Type::kMoore>::Cast<float>(input[base + i]) - mean;
    variance += centered * centered;
  }
  variance = Reduce(storage).Sum(variance);
  if (threadIdx.x == 0) inverse_std = rsqrtf(variance / dim + eps);
  __syncthreads();

  for (size_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float value =
        (Caster<Device::Type::kMoore>::Cast<float>(input[base + i]) - mean) *
        inverse_std * Caster<Device::Type::kMoore>::Cast<float>(weight[i]);
    const float offset =
        bias ? Caster<Device::Type::kMoore>::Cast<float>(bias[i]) : 0;
    out[base + i] = Caster<Device::Type::kMoore>::Cast<T>(value + offset);
  }
}
}  // namespace moore_layer_norm_detail

template <>
class Operator<LayerNorm, Device::Type::kMoore> : public LayerNorm {
 public:
  static bool supports(const Tensor input, const Tensor weight,
                       const std::optional<Tensor> bias, float, Tensor out) {
    return input.ndim() > 0 && input.size(-1) > 0 && input.IsContiguous() &&
           weight.IsContiguous() && out.IsContiguous() &&
           input.shape() == out.shape() && weight.ndim() == 1 &&
           weight.size(0) == input.size(-1) &&
           input.device().type() == Device::Type::kMoore &&
           input.device() == weight.device() &&
           input.device() == out.device() && input.dtype() == weight.dtype() &&
           input.dtype() == out.dtype() &&
           (input.dtype() == DataType::kFloat32 ||
            input.dtype() == DataType::kFloat16 ||
            input.dtype() == DataType::kBFloat16) &&
           (!bias || (bias->IsContiguous() && bias->shape() == weight.shape() &&
                      bias->dtype() == input.dtype() &&
                      bias->device() == input.device()));
  }

  Operator(const Tensor input, const Tensor weight,
           const std::optional<Tensor> bias, float eps, Tensor out)
      : LayerNorm(input, weight, bias, eps, out) {
    if (!supports(input, weight, bias, eps, out))
      throw std::invalid_argument(
          "Moore LayerNorm requires contiguous matching floating tensors and "
          "last-dimension affine parameters");
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor weight,
                  const std::optional<Tensor> bias, float eps,
                  Tensor out) const override {
    if (!out.numel()) return;
    DispatchFunc<
        List<DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16>>(
        input.dtype(),
        [&](auto tag) {
          using T = TypeMapType<Device::Type::kMoore, decltype(tag)::value>;
          moore_layer_norm_detail::
              Normalize<<<out.numel() / input.size(-1), 256, 0,
                          static_cast<musaStream_t>(stream_)>>>(
                  static_cast<const T*>(input.data()),
                  static_cast<const T*>(weight.data()),
                  bias ? static_cast<const T*>(bias->data()) : nullptr,
                  static_cast<T*>(out.data()), input.size(-1), eps);
        },
        "Moore LayerNorm");
    if (musaGetLastError() != musaSuccess)
      throw std::runtime_error("Moore LayerNorm launch failed");
  }
};
}  // namespace infini::ops
