#pragma once
#include <cstdlib>
#include <optional>
#include <string>
#include <tuple>

#include "../reshape_and_cache_flash/private_page.cuh"
#include "base/moore_capture_sequence.h"
namespace infini::ops::moore_capture {
namespace {
// During append-only decode each request owns its current physical tile.
// The final group (110,111,126,127) stays raw because 127 is about to be
// written. Other groups are complete before this kernel starts.
template <bool Concurrent = false>
__device__ __forceinline__ void PrepareTail(V4* data, unsigned char* meta,
                                            const int64_t* slots, int m) {
  const int req = blockIdx.x % 16;
  if (req >= m) return;
  const int slot = slots[req];
  if (slot < 0) return;
  const int x = slot % 128;
  if (x != 0 && x != 127) return;
  const int first =
      (slot / 256) * 512 + ((slot / 128) % 2) * 32 + (blockIdx.x / 16) * 128;
  const int t = threadIdx.x;
  if (x == 0) {
    for (int j = t; j < 8192; j += 128) {
      int w = first + (j / 4096) * 64;
      // Concurrent projection owns the K and V lanes for position zero.
      // Their 16 packs start at lanes 0 and 128 of the first group in each
      // head.
      if constexpr (Concurrent) {
        if (j % 4096 < 256 && j % 128 < 16) continue;
      }
      data[w * 128 + j % 4096] = V4{};
    }
    return;
  }
  for (int w = t / 32; w < 64; w += 4) {
    int idx = first + (w / 32) * 64 + w % 32;
    if (w % 32 != 31)
      moore_reshape_and_cache_flash_detail::seal(data, meta, idx, t % 32);
    else if (t % 32 == 0)
      meta[idx] = 15;
  }
}
template <int Width>
__global__ void layout(const BF* in, V4* a, int m, V4* data,
                       unsigned char* meta, const int64_t* slots) {
  if (data) PrepareTail(data, meta, slots, m);
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  int row = t % 32 / 4, l = t % 4, col = t / 32 * 16 * Width + l * 4 * Width;
  if constexpr (Width == 1) {
    V2 u = row < m ? *reinterpret_cast<const V2*>(in + row * 8192 + col) : V2{};
    V2 v = row + 8 < m
               ? *reinterpret_cast<const V2*>(in + (row + 8) * 8192 + col)
               : V2{};
    a[t] = V4{u[0], u[1], v[0], v[1]};
  } else {
    V4 u = row < m ? *reinterpret_cast<const V4*>(in + row * 8192 + col) : V4{};
    V4 v = row + 8 < m
               ? *reinterpret_cast<const V4*>(in + (row + 8) * 8192 + col)
               : V4{};
    int off = t / 32 * 64 + t % 32;
    a[off] = V4{u[0], u[1], v[0], v[1]};
    a[off + 32] = V4{u[2], u[3], v[2], v[3]};
  }
}
template <int FixedDepth, int Split, int G, int Mode>
__device__ __forceinline__ C SequenceAccumulate(const V4* a, const V2* b,
                                                const unsigned*, int h, int l,
                                                int z, int) {
  C d;
  w::fill_fragment(d, 0.f);
  constexpr int width = (Mode % 2) + 1;
  constexpr int length = 512 / (Split * width);
  const BF* base = reinterpret_cast<const BF*>(b) + (h * 8 + l / 4) * 8192;
#pragma unroll 1
  for (int step = 0; step < length; step += G) {
    V4 ax[G][width];
    V2 bx[G][width];
#pragma unroll
    for (int i = 0; i < G; i++) {
      const int id =
          Mode % 4 >= 2 ? step * Split + z * G + i : step + i + length * z;
      const BF* at = base + (id * 16 + (l % 4) * 4) * width;
      if constexpr (width == 1)
        bx[i][0] = *reinterpret_cast<const V2*>(at);
      else {
        V4 u = *reinterpret_cast<const V4*>(at);
        bx[i][0] = V2{u[0], u[1]};
        bx[i][1] = V2{u[2], u[3]};
      }
      if constexpr (Mode == 9) {
        // The full 16-row input has both halves of every warp fragment.
        // Match layout<2> without a staging buffer or an extra kernel.
        const BF* p = reinterpret_cast<const BF*>(a) + (l / 4) * 8192 +
                      id * 32 + (l % 4) * 8;
        uint4 lo = __ldg(reinterpret_cast<const uint4*>(p));
        uint4 hi = __ldg(reinterpret_cast<const uint4*>(p + 8 * 8192));
        ax[i][0] = V4{lo.x, lo.y, hi.x, hi.y};
        ax[i][1] = V4{lo.z, lo.w, hi.z, hi.w};
      } else {
#pragma unroll
        for (int j = 0; j < width; j++) ax[i][j] = a[(id * width + j) * 32 + l];
      }
    }
#pragma unroll
    for (int i = 0; i < G; i++) {
#pragma unroll
      for (int j = 0; j < width; j++) {
        A u;
        B v;
        *reinterpret_cast<V4*>(u.x) = ax[i][j];
        *reinterpret_cast<V2*>(v.x) = bx[i][j];
        w::mma_sync(d, u, v, d);
      }
    }
  }
  return d;
}
template <int Split, int W, int Groups, int Raw, int Mode>
__global__ void paired(const V4* a, const V2* b, const unsigned* flags,
                       const BF* bias, BF* out, const BF* cs,
                       const int64_t* pos, const int64_t* slots, BF* k, BF* v,
                       int m, unsigned char* metadata = nullptr) {
  if constexpr (Raw == 9 && Mode == 2) {
    // Only touch lanes disjoint from all CTAs writing the current token.
    if (blockIdx.x < 64 && threadIdx.x < 128)
      PrepareTail<true>(reinterpret_cast<V4*>(k), metadata, slots, m);
  }
  const int t = threadIdx.x, l = t % 32, hh = t / 32 % W, z = t / (32 * W);
  const int base = blockIdx.x * (W / 2), start = (base / 8) * 16 + base % 8;
  const int h = start + hh % (W / 2) + (hh / (W / 2)) * 8;
  const int head = base / 8;
  int row = t / (4 * W), dim = t % (4 * W);
  int col = start * 8 + dim;
  int index = -1;
  float cosine = 0, sine = 0;
  {
    if (row < m) {
      if (head >= 8) index = slots[row];
      if (head < 16) {
        int id = int(pos[row]) * 128 + col % 128;
        cosine = float(cs[id]);
        sine = float(cs[id + 64]);
      }
    }
  }
  C d = SequenceAccumulate<128, Split, Groups, Raw>(a, b, flags, h, l, z, 128);
  __shared__ __align__(256) float sm[Split][W][128];
  w::store_matrix_sync(&sm[z][hh][0], d, 8, w::mem_row_major);
  __syncthreads();
  if (t < 64 * W) {
    if (row >= m) return;
    const int tile = dim / 8, cell = row * 8 + dim % 8;
    float x = sm[0][tile][cell], y = sm[0][tile + W / 2][cell];
#pragma unroll
    for (int j = 1; j < Split; j++) {
      x += sm[j][tile][cell];
      y += sm[j][tile + W / 2][cell];
    }
    BF lx = __float2bfloat16_rn(x + float(bias[col]));
    BF ly = __float2bfloat16_rn(y + float(bias[col + 64]));
    if (head < 16) {
      const float lo = float(lx), hi = float(ly);
      lx = __float2bfloat16_rn(lo * cosine - hi * sine);
      ly = __float2bfloat16_rn(hi * cosine + lo * sine);
    }
    {
      out[row * 3072 + col] = lx;
      out[row * 3072 + col + 64] = ly;
    }
    if (index >= 0) {
      BF* dst;
      if constexpr (Mode == 2) {
        const int x = index % 128;
        const int w = (index / 256) * 512 + (index / 128 % 2) * 32 +
                      (head % 8) * 64 + (x % 16 / 2) * 4 + x / 32;
        const int pack = moore_reshape_and_cache_flash_detail::GroupOffset(w) +
                         (x % 2) * 16 + (x / 16 % 2) * 64 +
                         (head >= 16 ? 128 : 0);
        dst = k + pack * 8 + col % 128;
      } else {
        dst = (head < 16 ? k : v) + index * 1024 + col % 1024;
      }
      dst[0] = lx;
      dst[64] = ly;
    }
  }
}

using LinearArgs = std::tuple<Tensor, Tensor, std::optional<Tensor>, Tensor>;
using RotateArgs = std::tuple<Tensor, Tensor, std::optional<Tensor>, Tensor,
                              int64_t, bool, int64_t, bool>;
using CacheArgs = std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor,
                             std::string, Tensor, Tensor>;
}  // namespace
bool TryLower(const std::any& a, const std::any& b, const std::any& c,
              void* work, void* stream) {
  auto line = std::any_cast<LinearArgs>(&a);
  auto rotate = std::any_cast<RotateArgs>(&b);
  const auto* tagged = std::any_cast<std::pair<CacheArgs, bool>>(&c);
  auto cache = tagged ? &tagged->first : std::any_cast<CacheArgs>(&c);
  if (!line || !rotate || !cache || !work) return false;
  auto [x, w, bias, y] = *line;
  auto [pos, qk, key, cs, d, neox, start, inverse] = *rotate;
  auto [k, v, slots, ks, vs, dtype, kc, vc] = *cache;
  if (!bias || key || d != 128 || !neox || start != 0 || inverse ||
      dtype != "auto" || x.ndim() != 2 || (x.size(0) != 4 && x.size(0) != 16) ||
      x.size(1) != 8192 || w.shape() != Tensor::Shape{3072, 8192} ||
      bias->shape() != Tensor::Shape{3072})
    return false;
  const auto m = x.size(0);
  auto dev = x.device();
  if (dev.type() != Device::Type::kMoore || y.shape() != Tensor::Shape{m, 3072})
    return false;
  for (const auto& t : {x, w, *bias, y, kc, vc, cs}) {
    if (t.dtype() != DataType::kBFloat16 || !t.IsContiguous() || !t.data() ||
        t.device() != dev || reinterpret_cast<uintptr_t>(t.data()) % 16)
      return false;
  }
  for (const auto& t : {pos, slots}) {
    if (t.dtype() != DataType::kInt64 || !t.IsContiguous() || t.numel() != m ||
        !t.data() || t.device() != dev)
      return false;
  }
  if (cs.ndim() != 2 || cs.size(1) != 128 || !cs.size(0) || kc.ndim() != 4 ||
      vc.shape() != kc.shape() || kc.size(1) != 256 || kc.size(2) != 8 ||
      kc.size(3) != 128 || !kc.size(0) || kc.size(0) > 8192 || qk.ndim() < 3 ||
      qk.ndim() > 4 || qk.numel() != m * 2048 || qk.data() != y.data() ||
      qk.device() != dev || qk.dtype() != DataType::kBFloat16 ||
      qk.size(-2) != 16 || qk.size(-1) != 128 || qk.stride(-1) != 1 ||
      qk.stride(-2) != 128 || qk.stride(-3) != 3072)
    return false;
  auto out = static_cast<BF*>(y.data());
  if (k.data() != out + 1024 || v.data() != out + 2048) return false;
  for (const auto& t : {k, v}) {
    if (t.device() != dev || t.dtype() != DataType::kBFloat16 ||
        t.shape() != Tensor::Shape{m, 8, 128} || t.stride(0) != 3072 ||
        t.stride(1) != 128 || t.stride(2) != 1)
      return false;
  }
  auto st = static_cast<musaStream_t>(stream);
  const bool tiled = tagged && tagged->second;
  if (tiled && (kc.size(0) < 2 || kc.size(0) > 1025 ||
                static_cast<BF*>(vc.data()) !=
                    static_cast<BF*>(kc.data()) + kc.size(0) * 262144))
    return false;
  auto* data = tiled ? static_cast<V4*>(kc.data()) : nullptr;
  auto* meta =
      tiled ? static_cast<unsigned char*>(vc.data()) + (kc.size(0) - 1) * 524288
            : nullptr;
  if (m == 16 && tiled) {
    paired<4, 4, 2, 9, 2><<<96, 512, 0, st>>>(
        static_cast<const V4*>(x.data()), static_cast<const V2*>(w.data()),
        nullptr, static_cast<const BF*>(bias->data()), out,
        static_cast<const BF*>(cs.data()),
        static_cast<const int64_t*>(pos.data()),
        static_cast<const int64_t*>(slots.data()), static_cast<BF*>(kc.data()),
        static_cast<BF*>(vc.data()), m, meta);
    CheckLaunch();
    return true;
  }
  if (m == 16 && !tiled) {
    paired<4, 4, 2, 9, 1><<<96, 512, 0, st>>>(
        static_cast<const V4*>(x.data()), static_cast<const V2*>(w.data()),
        nullptr, static_cast<const BF*>(bias->data()), out,
        static_cast<const BF*>(cs.data()),
        static_cast<const int64_t*>(pos.data()),
        static_cast<const int64_t*>(slots.data()), static_cast<BF*>(kc.data()),
        static_cast<BF*>(vc.data()), m);
    CheckLaunch();
    return true;
  }
  layout<2><<<64, 128, 0, st>>>(static_cast<const BF*>(x.data()),
                                static_cast<V4*>(work), m, data, meta,
                                static_cast<const int64_t*>(slots.data()));
  CheckLaunch();
  if (tiled) {
    paired<4, 4, 2, 1, 2><<<96, 512, 0, st>>>(
        static_cast<const V4*>(work), static_cast<const V2*>(w.data()), nullptr,
        static_cast<const BF*>(bias->data()), out,
        static_cast<const BF*>(cs.data()),
        static_cast<const int64_t*>(pos.data()),
        static_cast<const int64_t*>(slots.data()), static_cast<BF*>(kc.data()),
        static_cast<BF*>(vc.data()), m);
  } else {
    paired<4, 4, 2, 1, 1><<<96, 512, 0, st>>>(
        static_cast<const V4*>(work), static_cast<const V2*>(w.data()), nullptr,
        static_cast<const BF*>(bias->data()), out,
        static_cast<const BF*>(cs.data()),
        static_cast<const int64_t*>(pos.data()),
        static_cast<const int64_t*>(slots.data()), static_cast<BF*>(kc.data()),
        static_cast<BF*>(vc.data()), m);
  }
  CheckLaunch();
  return true;
}
}  // namespace infini::ops::moore_capture
