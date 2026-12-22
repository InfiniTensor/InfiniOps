#pragma once
namespace infini::ops::moore_reshape_and_cache_flash_detail {
using V = unsigned __attribute__((ext_vector_type(4)));
// Adjacent logical groups share a pair of 32-lane sectors for each
// of their four vectors. The fourth pair is read only for raw groups.
// Metadata remains in logical group order.
__device__ __forceinline__ int GroupOffset(int w) {
  return (w / 2) * 256 + (w % 2) * 32;
}
__device__ __forceinline__ void seal(V* packed, unsigned char* meta, int w,
                                     int l) {
  V* ptr = packed + GroupOffset(w) + l;
  V a[4] = {ptr[0], ptr[64], ptr[128], ptr[192]};
  V b[4];
  unsigned err = 0;
#pragma unroll
  for (int j = 0; j < 4; j++) {
#pragma unroll
    for (int t = 0; t < 4; t++) {
      unsigned base = (j < 2 ? 116u : 114u) * 128;
      unsigned x = a[j][t];
      err |= ((x & 0x7fffu) - base) | ((x >> 16 & 0x7fffu) - base);
      b[j][t] = x - base * 65537u;
    }
  }
#pragma unroll
  for (int d = 8 / 2; d > 0; d /= 2)
    err |= __shfl_xor_sync(0xffffffff, err, d, 8);
  const bool raw = err >= 2048;
  unsigned bitmap = unsigned(raw) << (l / 8);
#pragma unroll
  for (int d = 16; d >= 8; d /= 2)
    bitmap |= __shfl_xor_sync(0xffffffff, bitmap, d, 32);
  if (!l) meta[w] = bitmap;
  V c[3];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    unsigned x = b[3][j];
    c[0][j] = b[0][j] | ((x << 11) & 0x78007800u);
    c[1][j] = b[1][j] | ((x << 7) & 0x78007800u);
    c[2][j] = b[2][j] | ((x << 3) & 0x38003800u) | ((x >> 1) & 0x40004000u);
  }
#pragma unroll
  for (int j = 0; j < 3; ++j) ptr[64 * j] = raw ? a[j] : c[j];
  if (raw) ptr[192] = a[3];
}
}  // namespace infini::ops::moore_reshape_and_cache_flash_detail
