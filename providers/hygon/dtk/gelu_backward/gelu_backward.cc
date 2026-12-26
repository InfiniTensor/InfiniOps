#include "../training_backend.h"
#include "../../../common/cuda_style/gelu/backward.cuh"

#include <cstdint>

namespace infini::ops::cuda_style::gelu_backward {
namespace {
// Specialize only the two dense launches. The shared plan still owns device,
// layout and dtype qualification, empty tensors and launch error checking.
struct PackedBackend : hygon_training::Backend {};

constexpr unsigned lanes = 4;
constexpr unsigned threads = 256;
constexpr unsigned min_elements = 1u << 20;

template <class T>
__global__ void dense_gelu_backward(const T *grad, const T *input, T *output, unsigned count) {
  const unsigned index = (blockIdx.x * blockDim.x + threadIdx.x) * lanes;
  if (index >= count) return;
  constexpr unsigned bytes = lanes * sizeof(T);
  alignas(bytes) T values[lanes], gradients[lanes];
  __builtin_memcpy(values, __builtin_assume_aligned(input + index, bytes), bytes);
  __builtin_memcpy(gradients, __builtin_assume_aligned(grad + index, bytes), bytes);
  // Match the FP32 evaluation order of the common exact derivative.
  constexpr float inv_sqrt_2 = 0.7071067811865475f;
  constexpr float inv_sqrt_2pi = 0.3989422804014327f;
#pragma unroll
  for (unsigned i = 0; i < lanes; ++i) {
    const float x = float(values[i]);
    const float derivative = 0.5f * (1.0f + erff(x * inv_sqrt_2)) +
                             x * expf(-0.5f * x * x) * inv_sqrt_2pi;
    values[i] = T(float(gradients[i]) * derivative);
  }
  __builtin_memcpy(__builtin_assume_aligned(output + index, bytes), values, bytes);
}

template <class T>
void launch_packed(const Context &ctx, const Contract::Args &a, unsigned grid, bool approximate) {
  const auto n = a.grad_input.numel();
  const auto *input = static_cast<const T *>(a.input.data());
  const auto *grad = static_cast<const T *>(a.grad_output.data());
  auto *output = static_cast<T *>(const_cast<void *>(a.grad_input.data()));
  const auto addresses = reinterpret_cast<std::uintptr_t>(input) |
                         reinterpret_cast<std::uintptr_t>(grad) |
                         reinterpret_cast<std::uintptr_t>(output);
  // Test live pointers on every launch. Keep the shared tanh derivative,
  // including its handling of finite inputs whose square overflows.
  if (approximate || n < min_elements || n > std::numeric_limits<unsigned>::max() ||
      n % lanes || addresses % (sizeof(T) * lanes)) {
    launch<T, hygon_training::Backend>(ctx, a, grid, approximate);
    return;
  }
  const auto blocks = static_cast<unsigned>(1 + (n - 1) / (threads * lanes));
  const auto stream = static_cast<PackedBackend::Stream>(ctx.stream);
  dense_gelu_backward<T><<<blocks, threads, 0, stream>>>(grad, input, output, n);
}
} // namespace

template <>
void launch<float, PackedBackend>(const Context &ctx, const Contract::Args &a,
                                  unsigned grid, bool approximate) {
  launch_packed<float>(ctx, a, grid, approximate);
}
template <>
void launch<PackedBackend::BFloat16, PackedBackend>(const Context &ctx, const Contract::Args &a,
                                                    unsigned grid, bool approximate) {
  launch_packed<PackedBackend::BFloat16>(ctx, a, grid, approximate);
}
} // namespace infini::ops::cuda_style::gelu_backward

namespace {
struct hygon_dtk_gelu_backward final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void hygon_dtk_gelu_backward::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::gelu_backward::add<cuda_style::gelu_backward::PackedBackend>(registry, "hygon.dtk");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_gelu_backward)
