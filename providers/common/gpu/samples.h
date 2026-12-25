#pragma once
#include "logical.h"
namespace {
// SplitMix64 applied to the per-invocation counter. No mutable generator state.
__device__ double unit(unsigned long long seed, unsigned long long index) {
  auto z = seed + 0x9e3779b97f4a7c15ULL * (index + 1);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return double((z ^ (z >> 31)) >> 11) * 0x1p-53;
}
template<bool Binary> __global__ void samples(Floating y, double lo, double hi,
                                              unsigned long long seed, Size offset) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < y.count; i += gridDim.x * blockDim.x) {
    const double u = unit(seed, offset + i);
    y.write(i, Binary ? float(u < hi) : float(lo + (hi - lo) * u));
  }
}
} // namespace
