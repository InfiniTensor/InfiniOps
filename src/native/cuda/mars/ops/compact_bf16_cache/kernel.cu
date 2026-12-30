#include <common/hpcc_bfloat16.h>

#include "kernel.h"
#include "native/cuda/mars/ops/flash_attn_workspace.h"

namespace infini::ops {
namespace cache_tiles {
using B = __hpcc_bfloat16;
using Vec = int __attribute__((ext_vector_type(4)));
using Pair = int __attribute__((ext_vector_type(2)));
using F = float __attribute__((ext_vector_type(4)));
// Four 64-token tiles per page and head. Each 32-element packet
// occupies three payload stripes, a one-byte exponent and a fourth
// stripe used only for exceptions. Open tiles stay in row-major order.

template <bool Key>
__device__ inline int element(int t, int h) {
  // Same lane ordering as the 16x16 dual MMA reads.
  int d = t / 256, s = (t / 64) % 4, r = (t / 16) % 4, l = t % 16;
  if constexpr (Key) return (16 * s + l) * 128 + 32 * d + 8 * r + h;
  return ((t / 64 % 2) * 32 + h / 4 * 16 + 4 * r + h % 4) * 128 + t / 128 * 16 +
         l;
}

__device__ inline void store(Vec* mem, unsigned char* code, int t, Vec* a) {
  unsigned lo = 255, hi = 0;
#pragma unroll
  for (int j = 0; j < 4; j++) {
#pragma unroll
    for (int h = 0; h < 8; h++) {
      unsigned e = (unsigned(a[j][h / 2]) >> (h % 2 * 16 + 7)) & 255;
      lo = min(lo, e);
      hi = max(hi, e);
    }
  }
  unsigned meta = hi - lo <= 15 ? min(lo, 240u) : 255u;
  code[t % 64 * 4 + t / 64] = meta;
  int i = t / 64 * 192 + t % 64;
  if (meta == 255)
    mem[768 + t] = a[3];
  else {
    unsigned add = meta * 0x00800080u;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      unsigned d = unsigned(a[3][j]) - add;
      a[0][j] = (unsigned(a[0][j]) - add) | ((d & 0x000f000f) << 11);
      a[1][j] = (unsigned(a[1][j]) - add) | ((d & 0x00f000f0) << 7);
      a[2][j] = (unsigned(a[2][j]) - add) | ((d & 0x07000700) << 3) |
                ((d & 0x80008000) >> 1);
    }
  }
  mem[i] = a[0];
  mem[i + 64] = a[1];
  mem[i + 128] = a[2];
}
__device__ inline void restore(const Vec* mem, const unsigned char* code, int t,
                               Vec* a) {
  int i = t / 64 * 192 + t % 64;
  unsigned meta = code[t % 64 * 4 + t / 64];
  a[0] = mem[i];
  a[1] = mem[i + 64];
  a[2] = mem[i + 128];
  if (meta == 255) {
    a[3] = mem[768 + t];
    return;
  }
  unsigned add = meta * 0x00800080u;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    unsigned f = a[0][j], g = a[1][j], h = a[2][j];
    unsigned d = ((f >> 11) & 0x000f000f) | ((g >> 7) & 0x00f000f0) |
                 ((h >> 3) & 0x07000700) | ((h << 1) & 0x80008000);
    a[0][j] = (f & 0x87ff87ff) + add;
    a[1][j] = (g & 0x87ff87ff) + add;
    a[2][j] = (h & 0x87ff87ff) + add;
    a[3][j] = d + add;
  }
}

// Varlen prefill uses the ordinary cache, including when a prompt is
// split over calls. Restore the previous prefix before any new writes.
template <bool Encode>
__global__ void transform(Vec* cache, unsigned char* tags, int capacity,
                          const int* pages, int stride, const int* lengths,
                          const int* offsets) {
  int b = blockIdx.y, tile = blockIdx.x / 16, head = blockIdx.x % 8,
      v = blockIdx.x / 8 % 2;
  int left = lengths[b] - tile * 64;
  if constexpr (!Encode) left -= offsets[b + 1] - offsets[b];
  if (left < 64) return;
  int page = pages[b * stride + tile / 4];
  if (unsigned(page) >= unsigned(capacity)) return;
  int idx = ((v * capacity + page) * 8 + head) * 4 + tile % 4;
  int t = threadIdx.x;
  __shared__ Vec buf[1024];
  auto* half = reinterpret_cast<unsigned short*>(buf);
  auto* mem = cache + idx * 1024;
  auto* code = tags + idx * 256;
  Vec a[4];
  if constexpr (Encode) {
#pragma unroll
    for (int g = 0; g < 4; g++) {
      int i = t + g * 256;
      buf[i] = mem[i];
    }
    __syncthreads();
  } else
    restore(mem, code, t, a);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    int i = t / 64 * 256 + t % 64 + j * 64;
#pragma unroll
    for (int h = 0; h < 4; h++) {
      int p = v ? element<false>(i, 2 * h) : element<true>(i, 2 * h);
      int r = v ? element<false>(i, 2 * h + 1) : p + 1;
      if constexpr (Encode)
        a[j][h] = unsigned(half[p]) | (unsigned(half[r]) << 16);
      else {
        half[p] = unsigned(a[j][h]) & 65535;
        half[r] = unsigned(a[j][h]) >> 16;
      }
    }
  }
  if constexpr (Encode)
    store(mem, code, t, a);
  else {
    __syncthreads();
#pragma unroll
    for (int g = 0; g < 4; g++) mem[t + g * 256] = buf[t + g * 256];
  }
}

template <bool Key>
__device__ inline void append(Vec* mem, unsigned char* code, int pos, B a,
                              B b) {
  int t = threadIdx.x;
  auto* dst = reinterpret_cast<B*>(mem);
  dst[pos * 128 + t] = a;
  dst[pos * 128 + t + 64] = b;
  if (pos != 63) return;
  __syncthreads();
  auto* half = reinterpret_cast<unsigned short*>(mem);
  Vec x[4][4];
#pragma unroll
  for (int g = 0; g < 4; g++) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      int i = g * 256 + t + j * 64;
#pragma unroll
      for (int h = 0; h < 4; h++) {
        int p = element<Key>(i, 2 * h), r = element<Key>(i, 2 * h + 1);
        x[g][j][h] = unsigned(half[p]) | (unsigned(half[r]) << 16);
      }
    }
  }
  __syncthreads();
#pragma unroll 1
  for (int g = 0; g < 4; g++) store(mem, code, g * 64 + t, x[g]);
}
__global__ void update(B* q, const B* k, const B* v, const B* bias,
                       const B* rope, const int64_t* pos, const int64_t* slots,
                       Vec* cache, unsigned char* tags, int capacity, int qs,
                       int ks, int vs) {
  int row = blockIdx.y, t = threadIdx.x, h = blockIdx.x % 8,
      which = blockIdx.x / 8;
  int j = h * 128 + t;
  int64_t slot = slots[row];
  if (which && (slot < 0 || slot >= capacity * 256)) return;
  int idx = which ? ((int(slot) / 256 + (which - 1) * capacity) * 8 + h) * 4 +
                        (int(slot) / 64) % 4
                  : 0;
  auto* src = which == 0   ? q + row * qs + j
              : which == 1 ? k + row * ks + j
                           : v + row * vs + j;
  B a = src[0], b = src[64];
  if (bias) {
    int i = which * 1024 + j;
    a = __float2bfloat16(__bfloat162float(a) + __bfloat162float(bias[i]));
    b = __float2bfloat16(__bfloat162float(b) + __bfloat162float(bias[i + 64]));
  }
  if (which == 2) {
    append<false>(cache + idx * 1024, tags + idx * 256, slot % 64, a, b);
    return;
  }
  auto* cs = rope + pos[row] * 128 + t;
  float c = __bfloat162float(cs[0]), s = __bfloat162float(cs[64]),
        x = __bfloat162float(a), y = __bfloat162float(b);
  a = __float2bfloat16(x * c - y * s);
  b = __float2bfloat16(y * c + x * s);
  if (which)
    append<true>(cache + idx * 1024, tags + idx * 256, slot % 64, a, b);
  else {
    q[row * qs + j] = a;
    q[row * qs + j + 64] = b;
  }
}

__device__ inline Pair prob(float a, float b, float c, float d) {
  alignas(8) B v[4] = {__float2bfloat16(a), __float2bfloat16(b),
                       __float2bfloat16(c), __float2bfloat16(d)};
  return *reinterpret_cast<Pair*>(v);
}
__device__ __forceinline__ void readrow(const Vec* __restrict__ x, int base,
                                        const unsigned* tags, int t, Vec* z) {
  // 64 tokens. Fetch the four bytes of metadata before the payloads.
  const unsigned code = tags[base / 16 + t];
  Vec a[4], b[4], c[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    int p = base + i * 192 + t;
    a[i] = x[p];
    b[i] = x[p + 64];
    c[i] = x[p + 128];
  }

  Vec tail[4];

#pragma unroll
  for (int j = 0; j < 4; j++) {
    unsigned index =
        ((code >> (j * 8)) & 255u) == 255 ? base + 768 + j * 64 + t : base;
    tail[j] = x[index];
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    unsigned meta = (code >> (i * 8)) & 255u;
    unsigned add = meta == 255 ? 0u : meta * 0x800080u;
    unsigned keep = meta == 255 ? ~0u : 0x87ff87ffu;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      unsigned f = a[i][j], g = b[i][j], h = c[i][j];
      unsigned d = ((f >> 11) & 0x000f000f) | ((g >> 7) & 0x00f000f0) |
                   ((h >> 3) & 0x07000700) | ((h << 1) & 0x80008000);
      z[i * 4][j] = (f & keep) + add;
      z[i * 4 + 1][j] = (g & keep) + add;
      z[i * 4 + 2][j] = (h & keep) + add;
      z[i * 4 + 3][j] = meta == 255 ? tail[i][j] : d + add;
    }
  }
}
template <int T, int Batch>
__global__ void tile(const Vec* __restrict__ q, const Vec* __restrict__ k,
                     const Vec* __restrict__ v, const int* len,
                     const int* pages, float* lse, F* out, int batch, int qs,
                     int stride, int capacity, const unsigned* tags) {
  int work = blockIdx.x;
  int width = (Batch ? Batch : batch) * 8;
  int p = work / (width * 4) * 4 + work % 4;
  int bh = work / 4 % width, b = bh / 8, t = threadIdx.x, h = t % 16,
      r = t / 16;
  int n = len[b] - p * T;
  if (n < 64) return;
  int page = pages[b * stride + p / 4];
  if (unsigned(page) >= unsigned(capacity)) return;
  int idx = (page * 8 + bh % 8) * 4 + p % 4;
  int base = idx * T * 16;

  int row = bh * (8192 / T) + p;
  constexpr int S = T / 16;
  F a[S] = {};
  Vec vs[4 * S], ks[4 * S];
  readrow(v, base, tags + capacity * 2048, t, vs);
  readrow(k, base, tags, t, ks);
#pragma unroll
  for (int d = 0; d < 4; d++) {
    Vec x = q[b * qs + bh % 8 * 16 + d * 4 + r];
#pragma unroll
    for (int s = 0; s < S; s++) {
      Vec y = ks[d * S + s];
      a[s] = __builtin_htc_mma_16x16x16bf16(y.xy, x.xy, a[s]);
      a[s] = __builtin_htc_mma_16x16x16bf16(y.zw, x.zw, a[s]);
    }
  }
  float mx = -1.e30f;
#pragma unroll
  for (int s = 0; s < S; s++) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float f = a[s][i] * 0.0883883476483f;
      a[s][i] = f;
      mx = fmaxf(mx, f);
    }
  }
  __shared__ float tmp[128];
  float* buf = tmp;
  buf[t] = mx;
  __syncthreads();
  mx = fmaxf(fmaxf(buf[h], buf[16 + h]), fmaxf(buf[h + 32], buf[h + 48]));
  float z = 0;
  Pair f[S];
#pragma unroll
  for (int s = 0; s < S; s++) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float u = __expf(a[s][i] - mx);
      z += u;
      a[s][i] = u;
    }
    f[s] = prob(a[s][0], a[s][1], a[s][2], a[s][3]);
  }
  buf = tmp + 64;
  buf[t] = z;
  __syncthreads();
  z = buf[h] + buf[16 + h] + buf[32 + h] + buf[48 + h];
  if (!t) lse[row] = mx + logf(z);
  F result = {};
#pragma unroll
  for (int d = 0; d < 8; d++) {
    F o = {};
#pragma unroll
    for (int s = 0; s < S / 2; s++) {
      o = __builtin_htc_mma_16x16x16bf16(vs[d * S / 2 + s].xy, f[s * 2], o);
      o = __builtin_htc_mma_16x16x16bf16(vs[d * S / 2 + s].zw, f[s * 2 + 1], o);
    }
    if (h == d) result = o;
  }
  if (h < 8) out[row * 32 + r * 8 + h] = result / z;
}
__device__ inline F four(const B* row) {
  union X {
    Pair v;
    unsigned short w[4];
  };
  X x;
  x.v = *reinterpret_cast<const Pair*>(row);
  F res;
#pragma unroll
  for (int i = 0; i < 4; i++) res[i] = __uint_as_float(unsigned(x.w[i]) << 16);
  return res;
}
// Read the final (open) tile by row. Each warp covers four tokens.
template <int T, int R>
__global__ void merge(const int* len, const float* lse, const F* out, B* y,
                      const B* q, const B* data, const int* pages, int stride,
                      int qs, int capacity) {
  const int bh = blockIdx.x, t = threadIdx.x, r = t / 32, d = t % 32,
            b = bh / 8, n = len[b] / 64, tail = len[b] % 64;
  if (n > 128 || (n == 128 && tail)) return;
  const int base = bh * 128, col = d % 8 * 16 + d / 8 * 4;
  __shared__ float wt[128], red[R];
  __shared__ F acc[R][32];
  float mx = -1.e30f;
  float score[4];
  F val[4];
  if (tail) {
    int page = pages[b * stride + n / 4];
    if (unsigned(page) >= unsigned(capacity)) return;
    const B* cur = data + ((page * 8 + bh % 8) * 4 + n % 4) * 8192;
    F query = four(q + b * qs + bh % 8 * 128 + d * 4);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      int row = j * R + r;
      float a = -1.e30f;
      val[j] = F{};
      if (row < tail) {
        F x = four(cur + row * 128 + d * 4) * query;
        val[j] = four(cur + capacity * 262144 + row * 128 + col);
        a = x[0] + x[1] + x[2] + x[3];
#pragma unroll
        for (int i = 16; i; i /= 2) a += __shfl_xor_sync(0xffffffffu, a, i, 32);
        a *= 0.0883883476483f;
      }
      score[j] = a;
      mx = fmaxf(mx, a);
    }
  }
  for (int j = t; j < n; j += 32 * R) mx = fmaxf(mx, lse[base + j]);
#pragma unroll
  for (int i = 16; i; i /= 2)
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, i, 32));
  if (!d) red[r] = mx;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < R; i++) mx = fmaxf(mx, red[i]);
  float z = 0;
  for (int j = t; j < n; j += 32 * R) {
    float a = __expf(lse[base + j] - mx);
    wt[j] = a;
    z += a;
  }
  __syncthreads();
#pragma unroll
  for (int i = 16; i; i /= 2) z += __shfl_xor_sync(0xffffffffu, z, i, 32);
  F sum = {};
  if (tail) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float w = __expf(score[j] - mx);
      z += w;
      sum += val[j] * w;
    }
  }
  if (!d) red[r] = z;
  for (int j = r; j < n; j += R) sum += wt[j] * out[(base + j) * 32 + d];
  acc[r][d] = sum;
  __syncthreads();
  if (!r) {
#pragma unroll
    for (int i = 1; i < R; i++) {
      sum += acc[i][d];
      z += red[i];
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
      y[bh * 128 + col + i] = __float2bfloat16(sum[i] / z);
  }
}
}  // namespace cache_tiles
void Operator<CompactBf16Cache, Device::Type::kMars>::operator()(
    Tensor q, const int64_t mode, const Tensor k, const Tensor v,
    const std::optional<Tensor> bias, const Tensor positions, const Tensor rope,
    const Tensor slots, const Tensor lengths, const Tensor pages,
    const std::optional<Tensor> offsets, Tensor cache, Tensor tags,
    Tensor out) const {
  using namespace cache_tiles;
  auto s = static_cast<hcStream_t>(stream_);
  mars_flash_attn::DeviceScope scope(q.device().index());
  int capacity = cache.size(1), batch = lengths.numel(),
      stride = pages.stride(0);
  auto* data = static_cast<Vec*>(cache.data());
  auto* code = static_cast<unsigned char*>(tags.data());
  auto* lens = static_cast<const int*>(lengths.data());
  auto* table = static_cast<const int*>(pages.data());
  if (mode != 0) {
    auto* off = static_cast<const int*>(offsets->data());
    dim3 grid(pages.size(1) * 64, batch);
    if (mode == 1)
      transform<true>
          <<<grid, 256, 0, s>>>(data, code, capacity, table, stride, lens, off);
    else
      transform<false>
          <<<grid, 256, 0, s>>>(data, code, capacity, table, stride, lens, off);
  } else {
    mars_flash_attn::LseWorkspace workspace(
        workspace_, workspace_size_in_bytes_, workspace_size_in_bytes(), s);
    auto* lse = static_cast<float*>(workspace.data());
    auto* partial = reinterpret_cast<F*>(lse + batch * 8 * 128);
    update<<<dim3(24, batch), 64, 0, s>>>(
        static_cast<B*>(q.data()), static_cast<const B*>(k.data()),
        static_cast<const B*>(v.data()),
        bias ? static_cast<const B*>(bias->data()) : nullptr,
        static_cast<const B*>(rope.data()),
        static_cast<const int64_t*>(positions.data()),
        static_cast<const int64_t*>(slots.data()), data, code, capacity,
        q.stride(0), k.stride(0), v.stride(0));
    auto launch = [&](auto b) {
      tile<64, decltype(b)::value><<<batch * 8 * 128, 64, 0, s>>>(
          static_cast<const Vec*>(q.data()), data, data + capacity * 32768,
          lens, table, lse, partial, batch, q.stride(0) / 8, stride, capacity,
          reinterpret_cast<unsigned*>(code));
    };
    if (batch == 16)
      launch(std::integral_constant<int, 16>{});
    else if (batch == 4)
      launch(std::integral_constant<int, 4>{});
    else
      launch(std::integral_constant<int, 0>{});
    merge<64, 16><<<batch * 8, 512, 0, s>>>(
        lens, lse, partial, static_cast<B*>(out.data()),
        static_cast<const B*>(q.data()), reinterpret_cast<const B*>(data),
        table, stride, q.stride(0), capacity);
  }
  if (hcGetLastError() != hcSuccess)
    throw std::runtime_error("Mars compact KV launch failed");
}
}  // namespace infini::ops
