#pragma once
#include "native/cuda/hygon/ops/silu_and_mul/fastbits.cuh"
namespace infini::ops::hygon_silu_buffer {
using Resource = unsigned __attribute__((ext_vector_type(4)));
extern __device__ unsigned short Load16(Resource, int, int, int) __asm(
    "llvm.amdgcn.raw.buffer.load.i16");
extern __device__ void Store16(unsigned short, Resource, int, int,
                               int) __asm("llvm.amdgcn.raw.buffer.store.i16");
__device__ __forceinline__ Resource MakeResource(const void* p,
                                                 unsigned bytes) {
  const uintptr_t base = reinterpret_cast<uintptr_t>(p);
  // Descriptor encoding verified in the installed gfx936 Triton binary.
  return Resource{static_cast<unsigned>(base),
                  static_cast<unsigned>(base >> 32), bytes, 0x27000U};
}
template <class Tag = void>
__global__ void Rows(__nv_bfloat16* out, const __nv_bfloat16* input,
                     unsigned hidden, unsigned rows) {
  const unsigned column = blockIdx.x * blockDim.x + threadIdx.x;
  if (column >= hidden) return;
  const unsigned row = blockIdx.y;
  const Resource source = MakeResource(input, rows * hidden * 4),
                 dest = MakeResource(out, rows * hidden * 2);
  const float gate =
      __uint_as_float(static_cast<unsigned>(
                          Load16(source, 2 * (row * 2 * hidden + column), 0, 0))
                      << 16);
  const float up = __uint_as_float(
      static_cast<unsigned>(
          Load16(source, 2 * (row * 2 * hidden + column + hidden), 0, 0))
      << 16);
  const float sig = __frcp_rn(__fadd_rn(1.f, __expf(-gate)));
  const float value = __fmul_rn(__fmul_rn(gate, sig), up);
  const unsigned bits = __float_as_uint(value);
  const unsigned rounded = (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
  Store16(static_cast<unsigned short>(
              (bits & 0x7fffffffU) > 0x7f800000U ? 0x7fffU : rounded),
          dest, 2 * (row * hidden + column), 0, 0);
}
}  // namespace infini::ops::hygon_silu_buffer
