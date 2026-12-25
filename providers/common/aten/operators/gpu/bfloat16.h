#pragma once

namespace infini::ops::aten_ops::gpu {
using Bits = unsigned short;

__device__ __forceinline__ float widen(Bits x) {
  return __uint_as_float(static_cast<unsigned>(x) << 16);
}

__device__ __forceinline__ Bits narrow(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP_PLATFORM_AMD__)
  Bits result;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(result) : "f"(x));
  return result;
#else
  // Round-to-nearest-even, including ties. Keep a NaN payload bit even
  // when truncating a float with all its payload in the low 16 bits.
  const unsigned u = __float_as_uint(x);
  const unsigned rounded = u + 0x7fffu + ((u >> 16) & 1u);
  return (u & 0x7fffffffu) > 0x7f800000u ? Bits(0x7fc0u) : Bits(rounded >> 16);
#endif
}

} // namespace infini::ops::aten_ops::gpu
