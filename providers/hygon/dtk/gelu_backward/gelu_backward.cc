#include "../training_backend.h"
#include "../../../common/cuda_style/gelu/backward.cuh"

#include <cstdint>
#include <type_traits>

extern "C" int hipStreamGetDevice(void *, int *);

namespace infini::ops::cuda_style::gelu_backward {
namespace {
// Specialize only the two dense launches. The shared plan still owns device,
// layout and dtype qualification, empty tensors and launch error checking.
struct PackedBackend : hygon_training::Backend {
  static bool current(const Context &ctx) {
    if (!hygon_training::Backend::current(ctx)) return false;
    int owner = -1;
    return !ctx.stream || (hipStreamGetDevice(ctx.stream, &owner) == 0 && owner == ctx.device.index());
  }
};

constexpr unsigned lanes = 4;
constexpr unsigned threads = 256;
constexpr unsigned min_elements = 1u << 20;

using BF16 = PackedBackend::BFloat16;
// BF16 magnitude codes for 2^-26, 16 and infinity.
constexpr unsigned tiny = 0x3280, saturated = 0x4180, infinity = 0x7f80;
constexpr unsigned per_sign = 4096;
constexpr unsigned special = per_sign - 128;
constexpr unsigned encodings = 2 * per_sign;
static_assert(saturated - tiny < special);
constexpr unsigned prefix = encodings * sizeof(float) / sizeof(BF16);
static_assert(sizeof(BF16) == 2 && prefix % (threads * lanes) == 0);

__device__ inline float exact_derivative(float x) {
  constexpr float inv_sqrt_2 = 0.7071067811865475f;
  constexpr float inv_sqrt_2pi = 0.3989422804014327f;
  return 0.5f * (1.0f + erff(x * inv_sqrt_2)) +
         x * expf(-0.5f * x * x) * inv_sqrt_2pi;
}

// Match the shared kernel's FP32 order, including saturated finite x
// whose square overflows. Non-finite x still follows the ordinary formula.
__device__ inline float tanh_derivative(float x) {
  constexpr float sqrt_2_over_pi = 0.7978845608028654f;
  constexpr float k = 0.044715f;
  const float x2 = x * x;
  const float t = tanhf(sqrt_2_over_pi * (x + k * x * x2));
  if (isfinite(x) && isinf(x2)) return 0.5f * (1.0f + t);
  return 0.5f * (1.0f + t) +
         0.5f * x * (1.0f - t * t) * sqrt_2_over_pi * (1.0f + 3.0f * k * x2);
}

// Magnitudes no larger than 2^-26 round to the same FP32 derivative
// (0.5). For finite magnitudes >= 16, erf and tanh saturate,
// and the second term vanishes. Keep all infinity and NaN encodings.
__device__ inline unsigned table_key(unsigned bits) {
  const unsigned magnitude = bits & 0x7fff;
  const unsigned bounded = min(max(magnitude, tiny), saturated) - tiny;
  const unsigned slot = magnitude >= infinity ? special + (magnitude - infinity) : bounded;
  return (bits >> 15) * per_sign + slot;
}

// The contract gives us a disjoint output. Its first prefix elements hold
// temporary FP32 derivatives until the final launch on this stream.
template <bool approximate>
__global__ void tabulate(BF16 *output) {
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned slot = index % per_sign;
  const auto bits = static_cast<std::uint16_t>(
      ((index / per_sign) << 15) | (slot >= special ? infinity + (slot - special) : tiny + slot));
  BF16 value;
  __builtin_memcpy(&value, &bits, sizeof(bits));
  const float derivative = approximate ? tanh_derivative(float(value)) : exact_derivative(float(value));
  __builtin_memcpy(output + 2 * index, &derivative, sizeof(float));
}

template <unsigned width>
__global__ void apply_table(const BF16 *grad, const BF16 *input,
                            const BF16 *__restrict__ table, BF16 *__restrict__ output) {
  const unsigned index = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  constexpr unsigned bytes = width * sizeof(BF16);
  alignas(bytes) std::uint16_t keys[width];
  alignas(bytes) BF16 gradients[width];
  __builtin_memcpy(keys, __builtin_assume_aligned(input + index, bytes), bytes);
  __builtin_memcpy(gradients, __builtin_assume_aligned(grad + index, bytes), bytes);
#pragma unroll
  for (unsigned i = 0; i < width; ++i) {
    float derivative;
    const auto *entry = table + 2 * table_key(keys[i]);
    __builtin_memcpy(&derivative, __builtin_assume_aligned(entry, sizeof(float)), sizeof(float));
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
  // Recheck the actual bindings after every prepared-plan rebind.
  if constexpr (std::is_same_v<T, BF16>) {
    constexpr unsigned width = 8;
    constexpr unsigned count = 4096 * 4304;
    static_assert((count - prefix) % (threads * width) == 0);
    if (approximate && n == count && a.input.ndim() == 3 &&
        a.input.size(1) == 4096 && a.input.size(2) == 4304 &&
        addresses % (sizeof(T) * width) == 0) {
      const auto stream = static_cast<PackedBackend::Stream>(ctx.stream);
      tabulate<true><<<encodings / threads, threads, 0, stream>>>(output);
      PackedBackend::check_launch();
      constexpr unsigned blocks = (count - prefix) / (threads * width);
      apply_table<width><<<blocks, threads, 0, stream>>>(
          grad + prefix, input + prefix, output, output + prefix);
      PackedBackend::check_launch();
      gelu_backward_kernel<<<prefix / threads, threads, 0, stream>>>(
          grad, input, output, prefix, true);
      return;
    }
  }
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
      tabulate<false><<<encodings / threads, threads, 0, stream>>>(output);
      PackedBackend::check_launch();
      constexpr unsigned first_blocks = prefix / (threads * lanes);
      constexpr unsigned lookup_threads = 128;
      const auto lookup_blocks = static_cast<unsigned>((n - prefix) / (lookup_threads * lanes));
      apply_table<lanes><<<lookup_blocks, lookup_threads, 0, stream>>>(
          grad + prefix, input + prefix, output, output + prefix);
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
