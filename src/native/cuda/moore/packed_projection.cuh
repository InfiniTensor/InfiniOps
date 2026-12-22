#pragma once
#include <mma.h>
#include <musa_runtime.h>

#include <stdexcept>

#include "base/internal_gate_up_swiglu.h"
#include "base/linear.h"
namespace infini::ops {
namespace {
using BF = __mt_bfloat16;
namespace w = mtmusa::wmma;
using A = w::fragment<w::matrix_a, 16, 8, 16, BF, w::row_major>;
using B = w::fragment<w::matrix_b, 16, 8, 16, BF, w::col_major>;
using C = w::fragment<w::accumulator, 16, 8, 16, float>;
using V2 = unsigned __attribute__((ext_vector_type(2)));
using V4 = unsigned __attribute__((ext_vector_type(4)));
constexpr int kWidth = internal::PackedGateUp::kReduction;

bool Aligned(Tensor t) {
  return t.data() && reinterpret_cast<uintptr_t>(t.data()) % 16 == 0;
}
void CheckLaunch() {
  auto status = musaGetLastError();
  if (status != musaSuccess)
    throw std::runtime_error(musaGetErrorString(status));
}

// Each warp processes four consecutive 8x16 fragments. The sign and low
// 11 bits of an in-range BF16 are sufficient to reproduce it exactly.
// A single exceptional bit pattern selects raw storage for the whole group.
__global__ void Encode(const BF* src, V2* data, unsigned* flags, int width,
                       int groups) {
  int row = blockIdx.y, group = blockIdx.x;
  int lane = threadIdx.x % 32;
  unsigned code[2][4];
  V2 original[4];
  bool raw = false;
  // Stage the four fragments in the same compact layout used by WMMA.
  __shared__ __align__(256) BF buf[4][8][16];
  for (int i = 0; i < 4; ++i) {
    if (lane < 16) {
      const int col = group * 64 + i * 16 + lane % 2 * 8;
      *reinterpret_cast<uint4*>(&buf[i][lane / 2][lane % 2 * 8]) =
          col < width ? *reinterpret_cast<const uint4*>(
                            src + (row * 8 + lane / 2) * width + col)
                      : uint4{};
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    B f;
#ifdef __MUSA_ARCH__
    w::load_matrix_sync(f, &buf[i][0][0], 16);
#endif
    original[i] = *reinterpret_cast<V2*>(f.x);
#pragma unroll
    for (int j = 0; j < 2; j++) {
      unsigned val = reinterpret_cast<unsigned*>(f.x)[j];
      unsigned lo = val & 0x7fffu, hi = (val >> 16) & 0x7fffu;
      raw |= lo < 0x3580u || lo >= 0x3d80u || hi < 0x3580u || hi >= 0x3d80u;
      code[i / 2][(i % 2) * 2 + j] = val - 0x35803580u;
    }
  }
  raw = __any_sync(0xffffffffu, raw);
  auto* base = data + (row * groups + group) * 128;
  if (raw) {
#pragma unroll
    for (int i = 0; i < 4; ++i) base[i * 32 + lane] = original[i];
    if (!lane) atomicOr(flags + row * 16 + group / 32, 1u << (group % 32));
  } else {
    V2 p[3];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      unsigned d = code[i][3];
      p[0][i] = code[i][0] | ((d << 11) & 0x78007800u);
      p[1][i] = code[i][1] | ((d << 7) & 0x78007800u);
      p[2][i] =
          code[i][2] | ((d << 3) & 0x38003800u) | ((d >> 1) & 0x40004000u);
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) base[i * 32 + lane] = p[i];
  }
}
__device__ __forceinline__ uint4 Unpack(unsigned x, unsigned y, unsigned z) {
  uint4 b;
  b.x = (x & 0x87ff87ffu) + 0x35803580u;
  b.y = (y & 0x87ff87ffu) + 0x35803580u;
  b.z = (z & 0x87ff87ffu) + 0x35803580u;
  b.w = ((x >> 11 & 0x000f000fu) | (y >> 7 & 0x00f000f0u) |
         (z >> 3 & 0x07000700u) | (z << 1 & 0x80008000u)) +
        0x35803580u;
  return b;
}

// Each warp consumes pairs of 64-channel groups. Round the first split
// up to a whole pair so trimming padding never changes the reduction order.
template <int FixedDepth>
__device__ __forceinline__ C Accumulate(const V4* a, const V2* b,
                                        const unsigned* flags, int h, int l,
                                        int z, int blocks) {
  constexpr int G = 2;
  const int depth = FixedDepth ? FixedDepth : blocks;
  const int first = ((depth + 3) / 4) * 2;
  const int groups = z ? depth - first : first;
  C d;
  w::fill_fragment(d, 0.f);
  const V4 masks = *reinterpret_cast<const V4*>(flags + h * 16);
  b += h * depth * 128;
#pragma unroll 1
  for (int step = 0; step < groups; step += G) {
    V2 code[G][4];
    V4 act[G][4];
    bool raw[G];
#pragma unroll
    for (int g = 0; g < G; g++) {
      int id = step + g + z * first;
      const unsigned mask = id < 64 ? (id < 32 ? masks[0] : masks[1])
                                    : (id < 96 ? masks[2] : masks[3]);
      raw[g] = ((mask >> (id % 32)) & 1u);
      int base = id * 128 + l;
#pragma unroll
      for (int j = 0; j < 4; j++) act[g][j] = a[base + j * 32];
#pragma unroll
      for (int j = 0; j < 3; j++) code[g][j] = b[base + j * 32];

      code[g][3] = b[base + (raw[g] ? 96 : 64)];
    }
#pragma unroll
    for (int g = 0; g < G; g++) {
      V2 weight[4];
      if (raw[g]) {
#pragma unroll
        for (int j = 0; j < 4; j++) weight[j] = code[g][j];
      } else {
#pragma unroll
        for (int i = 0; i < 2; i++) {
          uint4 v = Unpack(code[g][0][i], code[g][1][i], code[g][2][i]);
          weight[2 * i] = V2{v.x, v.y};
          weight[2 * i + 1] = V2{v.z, v.w};
        }
      }
#pragma unroll
      for (int j = 0; j < 4; j++) {
        A ax;
        B bx;
        *reinterpret_cast<V4*>(ax.x) = act[g][j];
        *reinterpret_cast<V2*>(bx.x) = weight[j];
        w::mma_sync(d, ax, bx, d);
      }
    }
  }
  return d;
}

}  // namespace
}  // namespace infini::ops
