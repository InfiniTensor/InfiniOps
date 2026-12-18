#pragma once
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cub/block/block_radix_sort.cuh>
#include <type_traits>

#include "base/deepseek_v4_c4_index.h"

namespace infini::ops {
namespace v4_c4 {
constexpr size_t kWidth = 128, kPage = 64,
                 kPageBytes = kPage * (kWidth + sizeof(float));
constexpr size_t kTop = 512;

static __device__ __forceinline__ float decode_e4m3(uint8_t bits);

template <bool ExpandedQuery = false>
static __global__ void transform(const __nv_bfloat16* in, const int32_t* slots,
                                 uint8_t* dst, float* scales, size_t count,
                                 size_t pages, size_t stride) {
  // Four independent 128-wide transforms per block. Each warp holds
  // four 32-element quarters and combines them in the original bit order.
  constexpr unsigned mask = 0xffffffffu;
  const unsigned lane = threadIdx.x % 32;
  for (size_t row = size_t(blockIdx.x) * 4 + threadIdx.x / 32; row < count;
       row += size_t(gridDim.x) * 4) {
    const int32_t slot = slots ? slots[row] : 0;
    if (slots && (slot < 0 || size_t(slot) / kPage >= pages)) continue;
    float a[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      a[j] = __bfloat162float(in[row * kWidth + lane + j * 32]);
#pragma unroll
    for (unsigned bit = 1; bit < 32; bit *= 2) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float other = __shfl_xor_sync(mask, a[j], bit);
        a[j] = (lane & bit) ? other - a[j] : a[j] + other;
      }
    }
    const float u = a[0] + a[1], v = a[0] - a[1];
    const float z = a[2] + a[3], t = a[2] - a[3];
    a[0] = u + z;
    a[1] = v + t;
    a[2] = u - z;
    a[3] = v - t;
    float peak = 1.e-4f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      a[j] *= 0.08838834764831845f;
      peak = fmaxf(peak, fabsf(a[j]));
    }
#pragma unroll
    for (unsigned bit = 16; bit; bit /= 2)
      peak = fmaxf(peak, __shfl_xor_sync(mask, peak, bit));
    const float scale = peak / 448.f;
    auto* page = slots ? dst + (size_t(slot) / kPage) * stride : nullptr;
    auto* bytes =
        slots ? page + (size_t(slot) % kPage) * kWidth : dst + row * kWidth;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const auto quantized =
          __nv_cvt_float_to_fp8(a[j] / scale, __NV_SATFINITE, __NV_E4M3);
      const unsigned i = lane + j * 32;
      if constexpr (ExpandedQuery)
        reinterpret_cast<__nv_bfloat16*>(dst)[row * kWidth + i] =
            __float2bfloat16(decode_e4m3(quantized));
      else
        bytes[i] = quantized;
    }
    if (!lane) {
      if (slots)
        reinterpret_cast<float*>(page + kPage * kWidth)[size_t(slot) % kPage] =
            scale;
      else
        scales[row] = scale;
    }
  }
}

static __device__ int32_t physical(const int32_t* pages, size_t pos,
                                   size_t page_count) {
  const auto page = pages[pos / kPage];
  return page < 0 || size_t(page) >= page_count
             ? -1
             : page * int(kPage) + int(pos % kPage);
}

static __global__ void ExpandKeys(const int32_t* table, const int32_t* lengths,
                                  const uint8_t* cache, __nv_bfloat16* keys,
                                  float* scales, int width, int pages,
                                  int stride) {
  const int row = blockIdx.y;
  const int pos = blockIdx.x * 4 + threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int id =
      pos < lengths[row] ? physical(table + row * width, pos, pages) : -1;
  const int item = row * width * kPage + pos;
  const auto* page = cache + size_t(id < 0 ? 0 : id / kPage) * stride;
  const int offset = id < 0 ? 0 : id % kPage;
  if (!lane)
    scales[item] =
        id < 0 ? -1.f
               : reinterpret_cast<const float*>(page + kPage * kWidth)[offset];
  const auto* values = page + offset * kWidth;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int c = lane + j * 32;
    keys[item * kWidth + c] = __float2bfloat16(decode_e4m3(values[c]));
  }
}

static __global__ void Combine(const float* dots, const float* qs,
                               const float* ks, const __nv_bfloat16* weights,
                               float* scores, int span) {
  const int row = blockIdx.y;
  const int pos = blockIdx.x * 64 + threadIdx.x;
  const int i = row * span + pos;
  const float scale = ks[i];
  float acc = 0;
#pragma unroll 8
  for (int h = 0; h < 64; ++h) {
    int head = row * 64 + h;
    acc += fmaxf(dots[head * span + pos] * scale * qs[head], 0.f) *
           __bfloat162float(weights[head]);
  }
  scores[i] = scale < 0.f ? -INFINITY : acc;
}

static __global__ void score(const uint8_t* query, const float* qs,
                             const __nv_bfloat16* weights, const int32_t* table,
                             const int32_t* lengths, const uint8_t* cache,
                             float* scores, size_t rows, size_t heads,
                             size_t width, size_t cache_pages, size_t stride,
                             size_t first_query = 0) {
  const unsigned lane = threadIdx.x % 32;
  const size_t span = width * kPage;
  const unsigned warps = blockDim.x / 32;
  for (size_t flat = blockIdx.x * warps + threadIdx.x / 32;
       flat < (rows - first_query) * span; flat += gridDim.x * warps) {
    const size_t query_row = flat / span, row = first_query + query_row,
                 pos = flat % span;
    if (lengths[row] <= int(kTop) || pos >= size_t(lengths[row])) continue;
    const auto id = physical(table + row * width, pos, cache_pages);
    if (id < 0) {
      if (lane == 0) scores[flat] = -INFINITY;
      continue;
    }
    const auto* page = cache + (size_t(id) / kPage) * stride;
    const auto offset = size_t(id) % kPage;
    float key[4];
#pragma unroll
    for (unsigned j = 0; j < 4; ++j)
      key[j] = decode_e4m3(page[offset * kWidth + lane + j * 32]);
    const float key_scale =
        reinterpret_cast<const float*>(page + kPage * kWidth)[offset];
    float total = 0;
    // Expand each quantized query only once. Every key reuses all query heads.
    const auto* expanded = reinterpret_cast<const __nv_bfloat16*>(query);
#pragma unroll 4
    for (size_t h = 0; h < heads; ++h) {
      const size_t head = query_row * heads + h;
      float v[4];
#pragma unroll
      for (unsigned j = 0; j < 4; ++j)
        v[j] =
            key[j] * __bfloat162float(expanded[head * kWidth + lane + j * 32]);
      float dot = (v[0] + v[2]) + (v[1] + v[3]);
#pragma unroll
      for (unsigned width = 16; width; width >>= 1)
        dot += __shfl_down_sync(0xffffffffu, dot, width, 32);
      if (lane == 0)
        total += fmaxf(dot * key_scale * qs[head], 0.f) *
                 __bfloat162float(weights[head]);
    }
    if (lane == 0) scores[flat] = total;
  }
}

static __device__ __forceinline__ float decode_e4m3(uint8_t bits) {
  const uint32_t exponent = (bits >> 3) & 15u;
  const uint32_t mantissa = bits & 7u;
  const float magnitude =
      exponent ? __uint_as_float(((exponent + 120u) << 23) | (mantissa << 20))
               : static_cast<float>(mantissa) * 0x1p-9f;
  return __uint_as_float(__float_as_uint(magnitude) |
                         (uint32_t(bits & 128u) << 24));
}

static __global__ void select_serial(float* scores, const int32_t* table,
                                     const int32_t* lengths, int32_t* out,
                                     size_t rows, size_t width,
                                     size_t cache_pages,
                                     size_t first_query = 0) {
  const size_t span = width * kPage;
  for (size_t row = blockIdx.x * blockDim.x + threadIdx.x; row < rows;
       row += gridDim.x * blockDim.x) {
    const size_t length =
        lengths[row] > 0 ? min(size_t(lengths[row]), span) : 0;
    for (size_t k = 0; k < kTop; ++k) {
      int32_t idx = -1;
      if (length <= kTop) {
        if (k < length) idx = physical(table + row * width, k, cache_pages);
      } else if (row >= first_query) {
        float best = -INFINITY;
        size_t chosen = 0;
        for (size_t j = 0; j < length; ++j) {
          const float value = scores[(row - first_query) * span + j];
          if (value > best) {
            best = value;
            chosen = j;
          }
        }
        if (best != -INFINITY) {
          idx = physical(table + row * width, chosen, cache_pages);
          scores[(row - first_query) * span + chosen] = -INFINITY;
        }
      }
      out[row * kTop + k] = idx;
    }
  }
}

static __device__ void write_sequential(const int32_t* table, int32_t* out,
                                        size_t length, size_t cache_pages) {
  for (size_t i = threadIdx.x; i < kTop; i += blockDim.x)
    out[i] = i < length ? physical(table, i, cache_pages) : -1;
}

static __global__ void select_sequential(const int32_t* table,
                                         const int32_t* lengths, int32_t* out,
                                         size_t rows, size_t width,
                                         size_t cache_pages) {
  const size_t span = width * kPage;
  for (size_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const size_t length =
        lengths[row] > 0 ? min(size_t(lengths[row]), span) : 0;
    write_sequential(table + row * width, out + row * kTop, length,
                     cache_pages);
  }
}

// The legacy selector ignores NaNs and -infinity, and keeps the first
// logical candidate on a tie. The low 32 bits encode that same tie break.
static __device__ uint64_t sort_key(float value, uint32_t index) {
  if (!(value > -INFINITY)) return 0;
  const uint32_t bits = value == 0.0f ? 0 : __float_as_uint(value);
  const uint32_t ordered =
      bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
  return (uint64_t(ordered) << 32) | uint64_t(~index);
}

// A bitonic network over striped keys. The logical position in the low
// bits supplies the stable tie break, including across warps.
template <int Threads, int Size>
static __global__ void select_network(const float* scores, const int32_t* table,
                                      const int32_t* lengths, int32_t* out,
                                      size_t rows, size_t width,
                                      size_t cache_pages,
                                      size_t first_query = 0) {
  static_assert(Threads >= kTop && Size % Threads == 0);
  constexpr int Items = Size / Threads;
  __shared__ uint64_t scratch[Size];
  const int t = threadIdx.x;
  const size_t row = blockIdx.x;
  if (row >= rows) return;
  const int span = int(width * kPage);
  const int length = max(0, min(lengths[row], span));
  const auto* pages = table + row * width;
  out += row * kTop;
  if (length <= int(kTop) || row < first_query) {
    write_sequential(pages, out, length <= int(kTop) ? length : 0, cache_pages);
    return;
  }
  const float* src = scores + (row - first_query) * span;
  uint64_t key[Items];
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int p = t + i * Threads;
    key[i] = p < length ? sort_key(src[p], p) : 0;
  }
#pragma unroll
  for (int size = 2; size <= Size; size *= 2) {
#pragma unroll
    for (int d = size / 2; d; d /= 2) {
      if (d >= Threads) {
#pragma unroll
        for (int i = 0; i < Items; ++i) {
          if (i & (d / Threads)) continue;
          const int j = i ^ (d / Threads);
          const auto a = key[i], b = key[j];
          const bool sw = (a < b) != bool((i * Threads) & size);
          key[i] = sw ? b : a;
          key[j] = sw ? a : b;
        }
      } else {
        if (d >= 32) {
#pragma unroll
          for (int i = 0; i < Items; ++i) scratch[t + i * Threads] = key[i];
          __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < Items; ++i) {
          // In the last merge only the first stripe can feed the output.
          if (size == Size && i * Threads >= int(kTop)) continue;
          const int p = t + i * Threads;
          const auto a = key[i];
          const uint64_t b =
              d >= 32 ? scratch[p ^ d]
                      : (uint64_t(__shfl_xor_sync(0xffffffffu,
                                                  uint32_t(a >> 32), d, 32))
                         << 32) |
                            __shfl_xor_sync(0xffffffffu, uint32_t(a), d, 32);
          const bool need_low = bool(p & size) != bool(t & d);
          key[i] = ((b > a) != need_low) ? b : a;
        }
        if (d >= 32) __syncthreads();
      }
    }
  }
  if (t < int(kTop))
    out[t] = key[0] ? physical(pages, ~uint32_t(key[0]), cache_pages) : -1;
}

constexpr unsigned kSelectThreads = 128;

template <unsigned Items, bool ScoreBitsOnly = false,
          unsigned Threads = kSelectThreads>
static __global__ void select_parallel(const float* scores,
                                       const int32_t* table,
                                       const int32_t* lengths, int32_t* out,
                                       size_t rows, size_t width,
                                       size_t cache_pages,
                                       size_t first_query = 0) {
  using Sort = cub::BlockRadixSort<uint64_t, Threads, Items>;
  __shared__ typename Sort::TempStorage scratch;
  const size_t span = width * kPage;
  for (size_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const size_t length =
        lengths[row] > 0 ? min(size_t(lengths[row]), span) : 0;
    const auto* row_table = table + row * width;
    auto* row_out = out + row * kTop;
    if (length <= kTop || row < first_query) {
      write_sequential(row_table, row_out, length <= kTop ? length : 0,
                       cache_pages);
      continue;
    }

    const auto* row_scores = scores + (row - first_query) * span;
    uint64_t keys[Items];
#pragma unroll
    for (unsigned i = 0; i < Items; ++i) {
      const unsigned pos = threadIdx.x * Items + i;
      keys[i] = pos < length ? sort_key(row_scores[pos], pos) : 0;
    }
    // The stable radix pass keeps input position order for ties.
    if constexpr (ScoreBitsOnly)
      Sort(scratch).SortDescending(keys, 32, 64);
    else
      Sort(scratch).SortDescending(keys);
#pragma unroll
    for (unsigned i = 0; i < Items; ++i) {
      const unsigned pos = threadIdx.x * Items + i;
      if (pos < kTop)
        row_out[pos] =
            keys[i] ? physical(row_table, ~uint32_t(keys[i]), cache_pages) : -1;
    }
    __syncthreads();
  }
}

// Long decode has only a few query rows. Sort bounded tiles independently
// then use the global rank of each tile's top-K, preserving the exact score
// order and the legacy first-logical-position tie break.
constexpr unsigned kLongSelectItems = 16;
constexpr unsigned kLongSelectTile = kSelectThreads * kLongSelectItems;
constexpr size_t kLongSelectMaxSpan = 32768;

inline bool use_long_parallel_select(size_t span, size_t query_rows,
                                     size_t first_query) {
  return !first_query && query_rows <= 16 && span > 4096 &&
         span <= kLongSelectMaxSpan;
}

inline size_t long_select_tiles(size_t span) {
  return (span + kLongSelectTile - 1) / kLongSelectTile;
}

template <bool ScoreBitsOnly>
static __global__ void select_long_tiles(const float* scores,
                                         const int32_t* lengths,
                                         uint64_t* partial, size_t rows,
                                         size_t span, size_t tiles) {
  using Sort = cub::BlockRadixSort<uint64_t, kSelectThreads, kLongSelectItems>;
  __shared__ typename Sort::TempStorage scratch;
  for (size_t job = blockIdx.x; job < rows * tiles; job += gridDim.x) {
    const size_t row = job / tiles;
    const size_t base = (job % tiles) * kLongSelectTile;
    const size_t length =
        lengths[row] > 0 ? min(size_t(lengths[row]), span) : 0;
    auto* output = partial + job * kTop;
    if (length <= kTop || base >= length) {
      for (size_t i = threadIdx.x; i < kTop; i += blockDim.x) output[i] = 0;
      continue;
    }
    uint64_t keys[kLongSelectItems];
#pragma unroll
    for (unsigned i = 0; i < kLongSelectItems; ++i) {
      const auto pos = base + threadIdx.x * kLongSelectItems + i;
      keys[i] = pos < length ? sort_key(scores[row * span + pos], pos) : 0;
    }
    if constexpr (ScoreBitsOnly)
      Sort(scratch).SortDescending(keys, 32, 64);
    else
      Sort(scratch).SortDescending(keys);
#pragma unroll
    for (unsigned i = 0; i < kLongSelectItems; ++i) {
      const unsigned pos = threadIdx.x * kLongSelectItems + i;
      if (pos < kTop) output[pos] = keys[i];
    }
    __syncthreads();
  }
}

static __global__ void merge_long_tiles(const uint64_t* partial,
                                        const int32_t* table,
                                        const int32_t* lengths, int32_t* out,
                                        size_t rows, size_t width,
                                        size_t cache_pages, size_t tiles) {
  const size_t span = width * kPage;
  for (size_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const size_t length =
        lengths[row] > 0 ? min(size_t(lengths[row]), span) : 0;
    auto* row_out = out + row * kTop;
    const auto* row_table = table + row * width;
    if (length <= kTop) {
      write_sequential(row_table, row_out, length, cache_pages);
      continue;
    }
    for (unsigned j = threadIdx.x; j < kTop; j += blockDim.x) row_out[j] = -1;
    __syncthreads();
    const auto* row_tiles = partial + row * tiles * kTop;
    for (size_t j = threadIdx.x; j < tiles * kTop; j += blockDim.x) {
      const auto key = row_tiles[j];
      if (!key) continue;
      size_t rank = j % kTop;
      for (size_t tile = 0; tile < tiles && rank < kTop; ++tile) {
        if (tile == j / kTop) continue;
        const auto* other = row_tiles + tile * kTop;
        unsigned lo = 0, hi = kTop;
        while (lo < hi) {
          const auto mid = lo + (hi - lo) / 2;
          if (other[mid] > key)
            lo = mid + 1;
          else
            hi = mid;
        }
        rank += lo;
      }
      if (rank < kTop)
        row_out[rank] = physical(row_table, ~uint32_t(key), cache_pages);
    }
    __syncthreads();
  }
}

// Prefill already has many independent rows. Reuse one block's shared
// memory for a row's tiles so no per-row partial lists remain in global memory.
template <bool ScoreBitsOnly>
static __global__ void select_prefill_long(const float* scores,
                                           const int32_t* table,
                                           const int32_t* lengths, int32_t* out,
                                           size_t rows, size_t width,
                                           size_t cache_pages,
                                           size_t first_query) {
  using Sort = cub::BlockRadixSort<uint64_t, kSelectThreads, kLongSelectItems>;
  __shared__ typename Sort::TempStorage scratch;
  __shared__ uint64_t top[2][kTop];
  __shared__ uint64_t tile_top[kTop];
  const size_t span = width * kPage;
  for (size_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const size_t length =
        lengths[row] > 0 ? min(size_t(lengths[row]), span) : 0;
    const auto* row_table = table + row * width;
    auto* row_out = out + row * kTop;
    if (length <= kTop || row < first_query) {
      write_sequential(row_table, row_out, length <= kTop ? length : 0,
                       cache_pages);
      continue;
    }
    const auto* row_scores = scores + (row - first_query) * span;
    unsigned active = 0;
    for (size_t base = 0; base < length; base += kLongSelectTile) {
      uint64_t keys[kLongSelectItems];
#pragma unroll
      for (unsigned i = 0; i < kLongSelectItems; ++i) {
        const size_t pos = base + threadIdx.x * kLongSelectItems + i;
        keys[i] = pos < length ? sort_key(row_scores[pos], pos) : 0;
      }
      if constexpr (ScoreBitsOnly)
        Sort(scratch).SortDescending(keys, 32, 64);
      else
        Sort(scratch).SortDescending(keys);

      auto* local = base ? tile_top : top[active];
#pragma unroll
      for (unsigned i = 0; i < kLongSelectItems; ++i) {
        const unsigned pos = threadIdx.x * kLongSelectItems + i;
        if (pos < kTop) local[pos] = keys[i];
      }
      __syncthreads();
      if (base) {
        const auto* best = top[active];
        auto* next = top[active ^ 1];
        for (unsigned rank = threadIdx.x; rank < kTop; rank += blockDim.x) {
          // Partition the first rank keys between the two sorted lists.
          // The next result is the greater of their remaining heads.
          unsigned lo = 0, hi = rank;
          while (lo < hi) {
            const unsigned mid = lo + (hi - lo) / 2;
            if (best[mid] >= tile_top[rank - mid - 1])
              lo = mid + 1;
            else
              hi = mid;
          }
          next[rank] = max(best[lo], tile_top[rank - lo]);
        }
        __syncthreads();
        active ^= 1;
      }
    }
    for (unsigned rank = threadIdx.x; rank < kTop; rank += blockDim.x) {
      const uint64_t key = top[active][rank];
      row_out[rank] =
          key ? physical(row_table, ~uint32_t(key), cache_pages) : -1;
    }
    __syncthreads();
  }
}

inline unsigned grid(size_t n) {
  return static_cast<unsigned>(std::min<size_t>(n, 65535));
}

inline bool supports_cache(Tensor key, Tensor slots, Tensor table,
                           Tensor lengths, Tensor cache, Tensor out) {
  if (key.device().type() != Device::Type::kIluvatar ||
      key.dtype() != DataType::kBFloat16 || key.ndim() != 2 ||
      key.size(1) != kWidth || table.ndim() != 2 || !table.size(0) ||
      !table.size(1) || table.size(1) > INT32_MAX / kPage ||
      cache.ndim() != 2 || !cache.size(0) ||
      cache.size(0) > INT32_MAX / kPage || cache.size(1) < kPageBytes ||
      cache.size(1) % sizeof(float))
    return false;
  const auto rows = table.size(0);
  if (slots.shape() != Tensor::Shape{key.size(0)} ||
      lengths.shape() != Tensor::Shape{rows} ||
      out.shape() != Tensor::Shape{rows, kTop} ||
      slots.dtype() != DataType::kInt32 ||
      lengths.dtype() != DataType::kInt32 ||
      table.dtype() != DataType::kInt32 || cache.dtype() != DataType::kUInt8 ||
      out.dtype() != DataType::kInt32)
    return false;
  for (const auto& tensor : {key, slots, table, lengths, cache, out})
    if (tensor.device() != key.device() || !tensor.IsContiguous()) return false;
  return true;
}

inline void write_key_cache(Tensor key, Tensor slots, Tensor cache,
                            cudaStream_t stream) {
  if (!key.size(0)) return;
  transform<false><<<grid((key.size(0) + 3) / 4), kWidth, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(key.data()),
      static_cast<const int32_t*>(slots.data()),
      static_cast<uint8_t*>(cache.data()), nullptr, key.size(0), cache.size(0),
      cache.size(1));
}

inline void sequential_indices(Tensor table, Tensor lengths, Tensor cache,
                               Tensor out, cudaStream_t stream) {
  select_sequential<<<grid(out.size(0)), kSelectThreads, 0, stream>>>(
      static_cast<const int32_t*>(table.data()),
      static_cast<const int32_t*>(lengths.data()),
      static_cast<int32_t*>(out.data()), out.size(0), table.size(1),
      cache.size(0));
}
}  // namespace v4_c4

template <>
class Operator<DeepseekV4C4Index, Device::Type::kIluvatar>
    : public DeepseekV4C4Index {
 public:
  static bool supports(Tensor k, Tensor slots, Tensor q, Tensor w, Tensor table,
                       Tensor lens, Tensor cache, Tensor out) {
    using namespace v4_c4;
    if (!supports_cache(k, slots, table, lens, cache, out) || q.ndim() != 3 ||
        !q.size(0) || q.size(0) > table.size(0) || !q.size(1) ||
        q.size(2) != kWidth ||
        w.shape() != Tensor::Shape{q.size(0), q.size(1)} ||
        q.dtype() != DataType::kBFloat16 || w.dtype() != DataType::kBFloat16 ||
        q.device() != k.device() || w.device() != k.device() ||
        !q.IsContiguous() || !w.IsContiguous())
      return false;
    const auto heads = q.size(1);
    return heads <= SIZE_MAX / (kWidth + sizeof(float)) &&
           q.size(0) <= SIZE_MAX / 2 / (heads * (kWidth + sizeof(float))) &&
           table.size(0) <=
               SIZE_MAX / 2 / (table.size(1) * kPage * sizeof(float));
  }
  Operator(Tensor k, Tensor slots, Tensor q, Tensor w, Tensor table,
           Tensor lens, Tensor cache, Tensor out)
      : DeepseekV4C4Index(k, slots, q, w, table, lens, cache, out) {
    if (!supports(k, slots, q, w, table, lens, cache, out))
      throw std::invalid_argument("Invalid DeepSeek V4 C4 index geometry");
    bytes_ = workspace_bytes(q, w, table);
    if (matrix_bytes(q, table) &&
        cublasCreate(&handle_) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("CoreX indexer handle creation failed");
  }
  ~Operator() override {
    if (handle_) cublasDestroy(handle_);
  }
  bool capture_safe() const override { return true; }
  size_t workspace_size_in_bytes() const override { return bytes_; }
  void operator()(Tensor k, Tensor slots, Tensor q, Tensor w, Tensor table,
                  Tensor lens, Tensor cache, Tensor out) const override {
    using namespace v4_c4;
    if (!supports(k, slots, q, w, table, lens, cache, out))
      throw std::invalid_argument("Invalid DeepSeek V4 C4 index execution");
    const auto required = workspace_bytes(q, w, table);
    if (required && (!workspace_ || workspace_size_in_bytes_ < required))
      throw std::invalid_argument(
          "Insufficient DeepSeek V4 C4 index workspace");
    const auto rows = table.size(0), query_rows = q.size(0), heads = q.size(1),
               width = table.size(1);
    const size_t first_query = rows - query_rows;
    const auto span = width * kPage;
    const auto stream = static_cast<cudaStream_t>(stream_);
    write_key_cache(k, slots, cache, stream);
    if (span <= kTop) {
      sequential_indices(table, lens, cache, out, stream);
    } else {
      auto* scores = static_cast<float*>(workspace_);
      auto* scales = scores + query_rows * span;
      auto* query = reinterpret_cast<uint8_t*>(scales + query_rows * heads);
      const auto* pages = static_cast<const int32_t*>(table.data());
      const auto* lengths = static_cast<const int32_t*>(lens.data());
      auto* output = static_cast<int32_t*>(out.data());
      const auto* weight_data = static_cast<const __nv_bfloat16*>(w.data());
      const auto* cache_data = static_cast<const uint8_t*>(cache.data());
      const auto enabled = [](const char* name) {
        const auto* value = std::getenv(name);
        return value && value[0] == '1' && value[1] == '\0';
      };
      transform<true>
          <<<grid((query_rows * heads + 3) / 4), kWidth, 0, stream>>>(
              static_cast<const __nv_bfloat16*>(q.data()), nullptr, query,
              scales, query_rows * heads, 0, 0);
      if (handle_) {
        const float alpha = 1.f, beta = 0.f;
        const size_t capacity = matrix_rows(query_rows, span);
        const size_t items = capacity * span;
        auto* keys = reinterpret_cast<__nv_bfloat16*>(
            static_cast<uint8_t*>(workspace_) +
            aligned_workspace(query_workspace(q, w, table)));
        auto* key_scales = reinterpret_cast<float*>(keys + items * kWidth);
        auto* dots = key_scales + items;
        if (cublasSetStream(handle_, stream) != CUBLAS_STATUS_SUCCESS)
          throw std::runtime_error("CoreX indexer stream setup failed");
        // All tiles are ordered on the provider stream. Reuse the expanded
        // key and dot-product scratch without retaining a full prefill matrix.
        for (size_t base = 0; base < query_rows; base += capacity) {
          const size_t count = std::min(capacity, query_rows - base);
          const size_t row = first_query + base;
          ExpandKeys<<<dim3(span / 4, count), 128, 0, stream>>>(
              pages + row * width, lengths + row, cache_data, keys, key_scales,
              width, cache.size(0), cache.size(1));
          const auto* q_tile = reinterpret_cast<const __nv_bfloat16*>(query) +
                               base * 64 * kWidth;
          if (cublasGemmStridedBatchedEx(
                  handle_, CUBLAS_OP_T, CUBLAS_OP_N, span, 64, 128, &alpha,
                  keys, CUDA_R_16BF, 128, span * 128, q_tile, CUDA_R_16BF, 128,
                  64 * 128, &beta, dots, CUDA_R_32F, span, span * 64, count,
                  CUDA_R_32F,
                  CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("CoreX batched C4 score failed");
          Combine<<<dim3(span / 64, count), 64, 0, stream>>>(
              dots, scales + base * 64, key_scales, weight_data + base * 64,
              scores + base * span, span);
        }
      } else {
        score<<<grid((query_rows * span + 3) / 4), kWidth, 0, stream>>>(
            query, scales, weight_data, pages, lengths, cache_data, scores,
            rows, heads, width, cache.size(0), cache.size(1), first_query);
      }

      const auto select = [&](auto num_items, auto high_bits) {
        select_parallel<decltype(num_items)::value, decltype(high_bits)::value>
            <<<grid(rows), kSelectThreads, 0, stream>>>(
                scores, pages, lengths, output, rows, width, cache.size(0),
                first_query);
      };
      const bool use_score_bits = enabled("INFINIOPS_DSV4_C4_SCORE_BITS_TOPK");
      const auto radix = [&](auto num_items) {
        if (use_score_bits)
          select(num_items, std::true_type{});
        else
          select(num_items, std::false_type{});
      };
      // One CTA per query for short decode and verification. Prefill
      // retains the smaller radix CTA to maximize resident rows.
      if (use_score_bits && rows <= 32 && span <= 2048) {
        if (span <= 1024)
          select_network<1024, 1024><<<grid(rows), 1024, 0, stream>>>(
              scores, pages, lengths, output, rows, width, cache.size(0),
              first_query);
        else
          select_network<1024, 2048><<<grid(rows), 1024, 0, stream>>>(
              scores, pages, lengths, output, rows, width, cache.size(0),
              first_query);
      } else if (span <= 1024)
        radix(std::integral_constant<unsigned, 8>{});
      else if (use_score_bits && span <= 1536)
        select(std::integral_constant<unsigned, 12>{}, std::true_type{});
      else if (span <= 2048)
        radix(std::integral_constant<unsigned, 16>{});
      else if (use_score_bits && span <= 2560)
        select(std::integral_constant<unsigned, 20>{}, std::true_type{});
      else if (use_score_bits && span <= 3072)
        select(std::integral_constant<unsigned, 24>{}, std::true_type{});
      else if (span <= 4096)
        radix(std::integral_constant<unsigned, 32>{});
      else if (use_long_parallel_select(span, query_rows, first_query)) {
        const auto tiles = long_select_tiles(span);
        auto* partial = reinterpret_cast<uint64_t*>(
            static_cast<uint8_t*>(workspace_) +
            aligned_workspace(query_workspace(q, w, table)));
        if (use_score_bits)
          select_long_tiles<true>
              <<<grid(rows * tiles), kSelectThreads, 0, stream>>>(
                  scores, lengths, partial, rows, span, tiles);
        else
          select_long_tiles<false>
              <<<grid(rows * tiles), kSelectThreads, 0, stream>>>(
                  scores, lengths, partial, rows, span, tiles);
        merge_long_tiles<<<grid(rows), kSelectThreads, 0, stream>>>(
            partial, pages, lengths, output, rows, width, cache.size(0), tiles);
      } else if (query_rows > 16 && span <= kLongSelectMaxSpan) {
        if (use_score_bits)
          select_prefill_long<true><<<grid(rows), kSelectThreads, 0, stream>>>(
              scores, pages, lengths, output, rows, width, cache.size(0),
              first_query);
        else
          select_prefill_long<false><<<grid(rows), kSelectThreads, 0, stream>>>(
              scores, pages, lengths, output, rows, width, cache.size(0),
              first_query);
      } else
        select_serial<<<grid((rows + 63) / 64), 64, 0, stream>>>(
            scores, pages, lengths, output, rows, width, cache.size(0),
            first_query);
    }
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("DeepSeek V4 C4 index launch failed");
  }

 private:
  static size_t query_workspace(Tensor query, Tensor weights, Tensor table) {
    const size_t span = table.size(1) * v4_c4::kPage;
    const size_t query_bytes = query.numel() * sizeof(__nv_bfloat16);
    return query_bytes +
           sizeof(float) * (weights.numel() + query.size(0) * span);
  }

  static size_t aligned_workspace(size_t n) {
    constexpr size_t alignment = alignof(uint64_t);
    return (n + alignment - 1) & ~(alignment - 1);
  }

  cublasHandle_t handle_{};
  static size_t matrix_rows(size_t rows, size_t span) {
    return std::min<size_t>(rows, 65536 / span);
  }
  static size_t matrix_bytes(Tensor query, Tensor table) {
    const size_t span = table.size(1) * v4_c4::kPage;
    // Cap additional scratch at 32.25 MiB for both decode and prefill.
    if (span <= v4_c4::kTop || span > 2048 || query.size(1) != 64) return 0;
    return matrix_rows(query.size(0), span) * span *
           (128 * sizeof(__nv_bfloat16) + 65 * sizeof(float));
  }

  static size_t workspace_bytes(Tensor query, Tensor weights, Tensor table) {
    using namespace v4_c4;
    const size_t span = table.size(1) * kPage;
    if (span <= kTop) return 0;
    const size_t base = query_workspace(query, weights, table);
    if (auto extra = matrix_bytes(query, table))
      return aligned_workspace(base) + extra;
    return use_long_parallel_select(span, query.size(0),
                                    table.size(0) - query.size(0))
               ? aligned_workspace(base) + query.size(0) *
                                               long_select_tiles(span) * kTop *
                                               sizeof(uint64_t)
               : base;
  }

  size_t bytes_{};
};
}  // namespace infini::ops
