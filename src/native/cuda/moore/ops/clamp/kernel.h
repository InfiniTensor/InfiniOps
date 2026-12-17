#ifndef INFINI_OPS_MOORE_CLAMP_KERNEL_H_
#define INFINI_OPS_MOORE_CLAMP_KERNEL_H_

#include <musa_runtime.h>

#include "base/clamp.h"

namespace infini::ops {
namespace moore_clamp_detail {
__global__ void ClampValues(const float* input, float* out, size_t count,
                            float minimum, float maximum) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    float value = input[i];
    if (value < minimum) value = minimum;
    if (value > maximum) value = maximum;
    out[i] = value;
  }
}
}  // namespace moore_clamp_detail

template <>
class Operator<Clamp, Device::Type::kMoore> : public Clamp {
 public:
  bool capture_safe() const override { return true; }
  static bool supports(const Tensor input, const std::optional<double> min,
                       const std::optional<double> max, Tensor out) {
    return (min || max) && input.dtype() == DataType::kFloat32 &&
           out.dtype() == input.dtype() && out.shape() == input.shape() &&
           input.device() == out.device() &&
           (!input.numel() || (input.IsContiguous() && out.IsContiguous()));
  }
  Operator(const Tensor input, const std::optional<double> min,
           const std::optional<double> max, Tensor out)
      : Clamp(input, min, max, out) {
    if (!supports(input, min, max, out))
      throw std::invalid_argument(
          "Moore Clamp requires contiguous FP32 tensors and scalar bounds");
  }
  void operator()(const Tensor input, const std::optional<double> min,
                  const std::optional<double> max, Tensor out) const override {
    if (!input.numel()) return;
    moore_clamp_detail::
        ClampValues<<<std::min<size_t>((input.numel() + 255) / 256, 65535), 256,
                      0, static_cast<musaStream_t>(stream_)>>>(
            static_cast<const float*>(input.data()),
            static_cast<float*>(out.data()), input.numel(),
            min.value_or(-INFINITY), max.value_or(INFINITY));
    if (musaGetLastError() != musaSuccess)
      throw std::runtime_error("Moore Clamp launch failed");
  }
  void operator()(const Tensor input, const std::optional<Tensor> min,
                  const std::optional<Tensor> max, Tensor out) const override {
    throw std::invalid_argument("Moore Clamp supports scalar bounds only");
  }
};
}  // namespace infini::ops
#endif
