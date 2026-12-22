#include "kernel.cuh"
#include "private_page.cuh"

namespace infini::ops::moore_reshape_and_cache_flash_detail {

__global__ void CopyToken(uint4* key_cache, uint4* value_cache,
                          const uint4* key, const uint4* value,
                          const int64_t* slots, ptrdiff_t key_stride,
                          ptrdiff_t value_stride) {
  const int token = blockIdx.y;
  const int pack = blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t slot = slots[token];
  if (slot < 0) return;
  const uint4 k = key[token * key_stride + pack];
  const uint4 v = value[token * value_stride + pack];
  key_cache[slot * kPacks + pack] = k;
  value_cache[slot * kPacks + pack] = v;
}

}  // namespace infini::ops::moore_reshape_and_cache_flash_detail

namespace infini::ops::moore_reshape_and_cache_flash_detail {
template <int Mode>
__global__ void Append(V* packed, unsigned char* meta, const V* k, const V* v,
                       const int64_t* slots, int ks, int vs) {
  int token = blockIdx.x;
  int slot = slots[token];
  if (slot < 0) return;
  const int t = threadIdx.x, page = slot / 256, tile = (slot / 128) % 2,
            x = slot % 128;
  const int first = page * 512 + tile * 32;
  if constexpr (Mode != 2) {
    // In a fresh tile, clear the unfilled rows. Adjacent writes in this
    // dispatch use forward, contiguous slots within the 128-token tile.
    if (x == 0) {
      const int span = min(128, int(gridDim.x) - token);
      int used = 1;
      if (span > 1 && slots[token + 1] == slot + 1) {
        if (slots[token + span - 1] == slot + span - 1)
          used = span;
        else
          while (used < span && slots[token + used] == slot + used) ++used;
      }
      for (int j = used * 16 + t; j < 128 * 16; j += blockDim.x) {
        int row = j / 16;
        int h = first + blockIdx.y * 64 + ((row % 16) / 2) * 4 + row / 32;
        V* dst = packed + GroupOffset(h) + (row % 2) * 16 + j % 16 +
                 ((row / 16) % 2) * 64;
        dst[0] = V{};
        dst[128] = V{};
      }
    }
    int lane = blockIdx.y * 16 + t;
    int w = first + blockIdx.y * 64 + ((x % 16) / 2) * 4 + x / 32;
    V* p =
        packed + GroupOffset(w) + (x % 2) * 16 + t % 16 + ((x / 16) % 2) * 64;
    if (t < 16) {
      p[0] = k[token * ks + lane];
      p[128] = v[token * vs + lane];
    }
    if constexpr (Mode == 0) return;
  }
  if (x != 127) return;
  if constexpr (Mode == 1) __syncthreads();
  for (int i = blockIdx.y * 32 + t / 32; i < (blockIdx.y + 1) * 32;
       i += blockDim.x / 32) {
    int w = first + (i / 32) * 64 + i % 32;
    seal(packed, meta, w, t % 32);
  }
}

void PrivateWrite(void* data, unsigned char* meta, const void* key,
                  const void* val, const int64_t* slots, int ks, int vs, int n,
                  musaStream_t st) {
  V* packed = static_cast<V*>(data);
  auto k = static_cast<const V*>(key), v = static_cast<const V*>(val);
  if (n <= 16) {
    Append<1><<<dim3(n, 8), 128, 0, st>>>(packed, meta, k, v, slots, ks, vs);
  } else {
    Append<0><<<dim3(n, 8), 32, 0, st>>>(packed, meta, k, v, slots, ks, vs);
    if (n >= 128)
      Append<2><<<dim3(n, 8), 128, 0, st>>>(packed, meta, k, v, slots, ks, vs);
  }
}
}  // namespace infini::ops::moore_reshape_and_cache_flash_detail
