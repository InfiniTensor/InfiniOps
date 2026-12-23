// From InfiniOps 4d32ac4, src/native/cuda/load_packed.cuh.
#pragma once
#include <cstdint>
#include <type_traits>
namespace infini::ops::nvidia {
// Contiguous tensor views can start at a non-vector-aligned element.
// Check base pointers and row strides before launch so the common case
// has no alignment branches inside the contraction loop.
inline bool Aligned16(const void* ptr) {
  return reinterpret_cast<uintptr_t>(ptr) % alignof(uint4) == 0;
}

template <bool aligned, typename T>
__device__ __forceinline__ uint4 LoadPacked16(const T* src) {
  static_assert(sizeof(T) == 2);
  if constexpr (aligned) return *reinterpret_cast<const uint4*>(src);
  uint4 value;
  auto* bytes = reinterpret_cast<unsigned char*>(&value);
  const auto* input = reinterpret_cast<const unsigned char*>(src);
#pragma unroll
  for (int i = 0; i < 16; ++i) bytes[i] = input[i];
  return value;
}
}  // namespace infini::ops::nvidia
