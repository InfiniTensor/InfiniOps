#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>

namespace {
namespace gate_math {
using BF = __nv_bfloat16;

// Match the DTK unary operations. In particular, the SiLU forward uses
// the native reciprocal while the derivative uses an ordinary division.
template<bool Gelu, bool Grad>
__device__ float2 factors(float x) {
  if constexpr (Gelu) {
    constexpr float c = 0.7978845608028654f, k = 0.044715f;
    const float scale = 1.f + tanhf(c * (x + k * x * x * x));
    if constexpr (!Grad) return {scale, 0.f};
    const float x2 = x * x;
    const float t = tanhf(c * (x + k * x * x2));
    const float left = 0.5f * (1.f + t);
    // Finite x can overflow x² after tanh has saturated.
    const float derivative = isfinite(x) && isinf(x2) ? left :
        left + 0.5f * x * (1.f - t * t) * c * (1.f + 3.f * k * x2);
    return {scale, derivative};
  } else {
    return {__frcp_rn(__fadd_rn(1.f, __expf(-x))), Grad ? 1.f / (1.f + expf(-x)) : 0.f};
  }
}

constexpr unsigned tiny = 0x3280; // 2^-26
constexpr unsigned inf = 0x7f80;
constexpr unsigned threads = 256;
template<bool Gelu> constexpr unsigned limit = Gelu ? 0x4180 : 0x4300; // 16 or 128
template<bool Gelu> constexpr unsigned per_sign = Gelu ? 4096 : 4608;
template<bool Grad> using Entry = std::conditional_t<Grad, float2, float>;

template<bool Gelu, bool Grad>
__global__ void tabulate(Entry<Grad> *table) {
  constexpr unsigned count = per_sign<Gelu>;
  static_assert(limit<Gelu> - tiny < count - 128);
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned slot = i % count;
  const auto bits = static_cast<std::uint16_t>(((i / count) << 15) |
      (slot >= count - 128 ? inf + slot - (count - 128) : tiny + slot));
  BF x;
  __builtin_memcpy(&x, &bits, sizeof(bits));
  const auto f = factors<Gelu, Grad>(float(x));
  if constexpr (Grad) table[i] = f;
  else table[i] = f.x;
}
} // namespace gate_math
} // namespace
