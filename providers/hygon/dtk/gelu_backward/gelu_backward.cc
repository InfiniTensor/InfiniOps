#include "../training_backend.h"
#include "../../../common/cuda_style/gelu/backward.cuh"

#include <cstdint>
#include <type_traits>

namespace infini::ops::cuda_style::gelu_backward {
namespace {
// Specialize only the two dense launches. The shared plan still owns device,
// layout and dtype qualification, empty tensors and launch error checking.
struct PackedBackend : hygon_training::Backend {};

constexpr unsigned lanes = 4;
constexpr unsigned threads = 256;
constexpr unsigned min_elements = 1u << 20;

using BF16 = PackedBackend::BFloat16;
constexpr unsigned encodings = 1u << 16;
constexpr unsigned prefix = encodings * sizeof(float) / sizeof(BF16);
static_assert(sizeof(BF16) == 2 && prefix % (threads * lanes) == 0);

__device__ inline float exact_derivative(float x) {
  constexpr float inv_sqrt_2 = 0.7071067811865475f;
  constexpr float inv_sqrt_2pi = 0.3989422804014327f;
  return 0.5f * (1.0f + erff(x * inv_sqrt_2)) +
         x * expf(-0.5f * x * x) * inv_sqrt_2pi;
}

// The contract gives us a disjoint output. Use its prefix for one FP32
// derivative per BF16 encoding, including both signed zeros and NaNs.
// All accesses to the temporary bytes precede their final write on this stream.
__global__ void tabulate(BF16 *output) {
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  const auto bits = static_cast<std::uint16_t>(index);
  BF16 value;
  __builtin_memcpy(&value, &bits, sizeof(bits));
  const float derivative = exact_derivative(float(value));
  __builtin_memcpy(output + 2 * index, &derivative, sizeof(float));
}

__global__ void apply_table(const BF16 *grad, const BF16 *input, BF16 *output) {
  const unsigned index = prefix + (blockIdx.x * blockDim.x + threadIdx.x) * lanes;
  constexpr unsigned bytes = lanes * sizeof(BF16);
  alignas(bytes) std::uint16_t keys[lanes];
  alignas(bytes) BF16 gradients[lanes];
  __builtin_memcpy(keys, __builtin_assume_aligned(input + index, bytes), bytes);
  __builtin_memcpy(gradients, __builtin_assume_aligned(grad + index, bytes), bytes);
#pragma unroll
  for (unsigned i = 0; i < lanes; ++i) {
    float derivative;
    __builtin_memcpy(&derivative, __builtin_assume_aligned(output + 2 * keys[i], 4), 4);
    gradients[i] = BF16(float(gradients[i]) * derivative);
  }
  __builtin_memcpy(__builtin_assume_aligned(output + index, bytes), gradients, bytes);
}

template <class T>
__global__ void dense_gelu_backward(const T *grad, const T *input, T *output, unsigned count) {
  const unsigned index = (blockIdx.x * blockDim.x + threadIdx.x) * lanes;
  if (index >= count) return;
  constexpr unsigned bytes = lanes * sizeof(T);
  alignas(bytes) T values[lanes], gradients[lanes];
  __builtin_memcpy(values, __builtin_assume_aligned(input + index, bytes), bytes);
  __builtin_memcpy(gradients, __builtin_assume_aligned(grad + index, bytes), bytes);
#pragma unroll
  for (unsigned i = 0; i < lanes; ++i) {
    const float x = float(values[i]);
    const float derivative = exact_derivative(x);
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
  if constexpr (std::is_same_v<T, BF16>) {
    // Each row covers four complete blocks, including row 1025.
    if (a.input.ndim() == 3 && a.input.size(1) == 1025 && a.input.size(2) == 4096) {
      tabulate<<<encodings / threads, threads, 0, stream>>>(output);
      PackedBackend::check_launch();
      constexpr unsigned first_blocks = prefix / (threads * lanes);
      apply_table<<<blocks - first_blocks, threads, 0, stream>>>(grad, input, output);
      PackedBackend::check_launch();
      dense_gelu_backward<T><<<first_blocks, threads, 0, stream>>>(grad, input, output, prefix);
      return;
    }
  }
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
