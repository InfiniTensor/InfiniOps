#pragma once

#include <infini/ops/contracts/gelu_backward.h>
#include <algorithm>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace infini::ops::cuda_style::gelu_backward {
using Contract = contracts::GeluBackward;

template<class T>
__global__ void gelu_backward_kernel(const T *grad, const T *input, T *output,
                                     std::size_t n, bool approximate) {
  constexpr float sqrt_2_over_pi = 0.7978845608028654f;
  constexpr float inv_sqrt_2 = 0.7071067811865475f;
  constexpr float inv_sqrt_2pi = 0.3989422804014327f;
  constexpr float k = 0.044715f;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += std::size_t(gridDim.x) * blockDim.x) {
    const float x = float(input[i]);
    float derivative;
    if (approximate) {
      const float x2 = x * x;
      const float t = tanhf(sqrt_2_over_pi * (x + k * x * x2));
      // A finite input can overflow x^2 after tanh has already saturated.
      // Keep the ordinary formula (including its NaN/Inf behavior) otherwise.
      if (isfinite(x) && isinf(x2))
        derivative = 0.5f * (1.0f + t);
      else
        derivative = 0.5f * (1.0f + t) +
                     0.5f * x * (1.0f - t * t) * sqrt_2_over_pi * (1.0f + 3.0f * k * x2);
    } else {
      derivative = 0.5f * (1.0f + erff(x * inv_sqrt_2)) +
                   x * expf(-0.5f * x * x) * inv_sqrt_2pi;
    }
    output[i] = T(float(grad[i]) * derivative);
  }
}
template<class T, class Backend>
void launch(const Context &ctx, const Contract::Args &a, unsigned grid, bool approximate) {
  gelu_backward_kernel<<<grid, 256, 0, static_cast<typename Backend::Stream>(ctx.stream)>>>(
      static_cast<const T *>(a.grad_output.data()), static_cast<const T *>(a.input.data()),
      static_cast<T *>(const_cast<void *>(a.grad_input.data())), a.grad_input.numel(), approximate);
}
template<class Backend>
class Plan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) override {
    const auto n = a.grad_input.numel();
    if (!n) return;
    const auto grid = unsigned(std::min<std::size_t>(1 + (n - 1) / 256, 65535));
    if (a.input.dtype() == DataType::kFloat32) launch<float, Backend>(ctx, a, grid, attrs.tanh_approximation);
    else if (a.input.dtype() == DataType::kFloat16) launch<__half, Backend>(ctx, a, grid, attrs.tanh_approximation);
    else launch<typename Backend::BFloat16, Backend>(ctx, a, grid, attrs.tanh_approximation);
    Backend::check_launch();
  }
};
template<class Backend>
void add(sdk::Registry &registry, const std::string &prefix) {
  constexpr auto device = Backend::device;
  const auto id = prefix + ".gelu_backward:" + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &) {
      const auto type = a.input.dtype();
      if (ctx.device.type() != device ||
          (type != DataType::kFloat32 && type != DataType::kFloat16 && type != DataType::kBFloat16) ||
          !a.input.IsContiguous() || !a.grad_output.IsContiguous() || !a.grad_input.IsContiguous() ||
          a.grad_input.numel() > std::numeric_limits<std::ptrdiff_t>::max() / a.grad_input.element_size() ||
          !Backend::current(ctx))
        return Support::No("GeluBackward requires contiguous floating tensors on the active device");
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &, const Contract::Attrs &) { return std::make_unique<Plan<Backend>>(); }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace infini::ops::cuda_style::gelu_backward
