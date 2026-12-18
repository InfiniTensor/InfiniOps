#ifndef INFINI_OPS_ILUVATAR_DEEPSEEK_V4_SPARSE_MLA_H_
#define INFINI_OPS_ILUVATAR_DEEPSEEK_V4_SPARSE_MLA_H_

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#ifdef ILUVATAR_DSV4_CUINFER
#include <ixinfer.h>

#include <cub/block/block_scan.cuh>
#endif

#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "base/deepseek_v4_sparse_mla.h"
#include "native/cuda/iluvatar/caster.cuh"

namespace infini::ops {
namespace v4_sparse_mla_detail {
constexpr size_t kDim = 512;
constexpr size_t kNope = 448;
constexpr size_t kValueBytes = 576;
constexpr unsigned kThreads = 128;
constexpr size_t kFlashMlaMaxRows = 3072;

struct Pages {
  const uint8_t* data{};
  const int32_t* indices{};
  const int32_t* lengths{};
  size_t page_count{};
  size_t page_stride{};
  size_t page_tokens{};
  size_t index_width{};
  size_t decoded_first_token{}, decoded_tokens{};
};

inline int device_partitions(const Tensor& query) {
  int partitions{};
  if (cudaDeviceGetAttribute(&partitions, cudaDevAttrMultiProcessorCount,
                             query.device().index()) != cudaSuccess)
    throw std::runtime_error("DeepSeek V4 sparse MLA device query failed");
  return partitions;
}

inline Pages pages_for(const Tensor& p, const Tensor& ids, const Tensor& lens,
                       size_t tokens) {
  return {static_cast<const uint8_t*>(p.data()),
          static_cast<const int32_t*>(ids.data()),
          static_cast<const int32_t*>(lens.data()),
          p.size(0),
          p.size(1),
          tokens,
          ids.size(1)};
}

// E4M3 finite-only encoding used by DeepSeek V4's packed cache.
static __device__ float decode_fp8(uint8_t byte) {
  const int exponent = (byte >> 3) & 15;
  const int mantissa = byte & 7;
  if (exponent == 15 && mantissa == 7) return NAN;
  const float value = exponent ? ldexpf(1.0f + mantissa * 0.125f, exponent - 7)
                               : ldexpf(static_cast<float>(mantissa), -9);
  return byte & 128 ? -value : value;
}

static __device__ float value_at(const uint8_t* values,
                                 const uint8_t* exponents, size_t channel) {
  if (channel < kNope) {
    const uint32_t bits = values[channel];
    const int e = (bits >> 3) & 15;
    const int scale = exponents[channel / 64];
    const int adjusted = e + scale - 7;
    if (e && adjusted > 0 && adjusted < 255 && (bits & 127u) != 127u)
      return __uint_as_float(((bits & 128u) << 24) |
                             (uint32_t(adjusted) << 23) | ((bits & 7u) << 20));
    return ldexpf(decode_fp8(bits), scale - 127);
  }
  return __bfloat162float(
      reinterpret_cast<const __nv_bfloat16*>(values + kNope)[channel - kNope]);
}

template <class T>
__global__ void AttendUnrounded(const T* q, const float* sink, Pages first,
                                Pages second, T* out, size_t rows, size_t heads,
                                float scale) {
  __shared__ float reduce[kThreads];
  __shared__ float past_weight, new_weight, denominator;
  const unsigned lane = threadIdx.x;
  for (size_t block = blockIdx.x; block < rows * heads; block += gridDim.x) {
    const auto row = block / heads, head = block % heads;
    float accum[4] = {};
    float query[4];
    for (size_t i = 0; i < 4; ++i) {
      query[i] = Caster<Device::Type::kIluvatar>::template Cast<float>(
          q[block * kDim + i * kThreads + lane]);
    }
    const auto sink_score = sink[head];
    float maximum = sink_score;
    if (lane == 0) denominator = sink_score == -INFINITY ? 0.0f : 1.0f;
    for (int source = 0; source < 2; ++source) {
      const Pages table = source == 0 ? first : second;
      if (!table.data) continue;
      const int32_t length = table.lengths[row];
      const size_t positive = length <= 0 ? 0 : static_cast<size_t>(length);
      const size_t count =
          positive < table.index_width ? positive : table.index_width;
      for (size_t i = 0; i < count; ++i) {
        const int32_t id = table.indices[row * table.index_width + i];
        if (id < 0 ||
            static_cast<size_t>(id) / table.page_tokens >= table.page_count)
          continue;
        const auto page = static_cast<size_t>(id) / table.page_tokens;
        const auto offset = static_cast<size_t>(id) % table.page_tokens;
        const auto* raw = table.data + page * table.page_stride;
        const auto* values = raw + offset * kValueBytes;
        const auto* exponents =
            raw + table.page_tokens * kValueBytes + offset * 8;
        float kv[4];
        float local = 0.0f;
        for (size_t j = 0; j < 4; ++j) {
          kv[j] = value_at(values, exponents, j * kThreads + lane);
          local += query[j] * kv[j];
        }
        reduce[lane] = local;
        __syncthreads();
        for (unsigned width = kThreads / 2; width; width /= 2) {
          if (lane < width) reduce[lane] += reduce[lane + width];
          __syncthreads();
        }
        if (lane == 0) {
          const float score = reduce[0] * scale;
          const float next = fmaxf(score, maximum);
          past_weight = maximum == -INFINITY ? 0.0f : expf(maximum - next);
          new_weight = next == INFINITY ? 0.0f : expf(score - next);
          if (maximum == INFINITY) past_weight = 1.0f;
          maximum = next;
          denominator = denominator * past_weight + new_weight;
        }
        __syncthreads();
        for (size_t j = 0; j < 4; ++j) {
          accum[j] = accum[j] * past_weight + kv[j] * new_weight;
        }
        __syncthreads();
      }
    }
    __syncthreads();
    for (size_t j = 0; j < 4; ++j) {
      out[block * kDim + j * kThreads + lane] =
          Caster<Device::Type::kIluvatar>::template Cast<T>(
              denominator ? accum[j] / denominator : 0.0f);
    }
    __syncthreads();
  }
}
constexpr size_t kMaxKeyTile = 128;

static __device__ bool valid_key(const Pages& table, int32_t id) {
  return id >= 0 &&
         static_cast<size_t>(id) / table.page_tokens < table.page_count;
}

static __device__ void load_key(const Pages& table, int32_t id, unsigned lane,
                                float (&kv)[4]) {
  const size_t page = static_cast<size_t>(id) / table.page_tokens;
  const size_t offset = static_cast<size_t>(id) % table.page_tokens;
  const auto* raw = table.data + page * table.page_stride;
  const auto* values = raw + offset * kValueBytes;
  const auto* exponents = raw + table.page_tokens * kValueBytes + offset * 8;
  for (size_t j = 0; j < 4; ++j) {
    kv[j] = value_at(values, exponents, j * kThreads + lane);
  }
}

template <class T, bool Split = false>
__global__ void Attend(const T* q, const float* sink, Pages first, Pages second,
                       T* out, size_t rows, size_t heads, float scale,
                       int parallel_queries, float* partial = nullptr) {
  using Convert = Caster<Device::Type::kIluvatar>;
  __shared__ float scores[kMaxKeyTile];
  __shared__ float weights[kMaxKeyTile];
  __shared__ float prior_weight, tile_weight, denominator;
  const unsigned lane = threadIdx.x;
  const bool online_tiles =
      rows >= static_cast<size_t>(parallel_queries) && second.data;
  const size_t keys_per_tile = rows > 1 && !second.data ? 128 : 64;
  for (size_t block = blockIdx.x; block < rows * heads; block += gridDim.x) {
    const auto row = block / heads, head = block % heads;
    float accum[4] = {};
    const unsigned thread = lane & 31;
    float query[4][4];
#pragma unroll
    for (unsigned part = 0; part < 4; ++part) {
#pragma unroll
      for (unsigned j = 0; j < 4; ++j)
        query[part][j] = Convert::template Cast<float>(
            q[block * kDim + j * kThreads + part * 32 + thread]);
    }
    float maximum = -INFINITY;
    if (lane == 0) denominator = 0.0f;
    for (int source = 0; source < 2; ++source) {
      const Pages table = source == 0 ? first : second;
      if (!table.data) continue;
      const unsigned first_tiles = (first.index_width + 63) / 64;
      if constexpr (Split) {
        if ((blockIdx.y >= first_tiles) != bool(source)) continue;
      }
      const int32_t length = table.lengths[row];
      const size_t positive = length <= 0 ? 0 : static_cast<size_t>(length);
      const size_t count =
          positive < table.index_width ? positive : table.index_width;
      const auto* indices = table.indices + row * table.index_width;
      const size_t begin =
          Split ? (blockIdx.y - (source ? first_tiles : 0)) * 64 : 0;
      for (size_t start = begin; start < count;
           start += Split ? count : keys_per_tile) {
        const size_t remaining = count - start;
        const size_t tile_size =
            remaining < keys_per_tile ? remaining : keys_per_tile;
        // Assign one warp per key. Preserve the original 128-lane
        // reduction order in registers before the final warp reduction.
        for (size_t i = lane / 32; i < tile_size; i += kThreads / 32) {
          const int32_t id = indices[start + i];
          if (!valid_key(table, id)) {
            if (!thread) scores[i] = -INFINITY;
            continue;
          }
          float sums[4] = {};
#pragma unroll
          for (unsigned part = 0; part < 4; ++part) {
            float kv[4];
            load_key(table, id, part * 32 + thread, kv);
#pragma unroll
            for (unsigned j = 0; j < 4; ++j)
              sums[part] += query[part][j] * kv[j];
          }
          float dot = (sums[0] + sums[2]) + (sums[1] + sums[3]);
#pragma unroll
          for (unsigned width = 16; width; width >>= 1)
            dot += __shfl_down_sync(0xffffffffu, dot, width, 32);
          if (!thread) scores[i] = dot * scale;
        }
        __syncthreads();
        // Warp 0 normalizes a tile. All lanes see the same running maximum.
        // Keep the denominator in FP32 and round only the value multipliers.
        if (lane < 32) {
          float tile_max = -INFINITY;
          for (size_t i = lane; i < tile_size; i += 32)
            tile_max = fmaxf(tile_max, scores[i]);
#pragma unroll
          for (int step = 16; step; step >>= 1)
            tile_max = fmaxf(tile_max,
                             __shfl_xor_sync(0xffffffffu, tile_max, step, 32));
          const float next = fmaxf(maximum, tile_max);
          const float shift = online_tiles ? next : tile_max;
          float mass = 0.0f;
          for (size_t i = lane; i < tile_size; i += 32) {
            const float score = scores[i];
            const float prob =
                score == -INFINITY
                    ? 0.0f
                    : (score == shift ? 1.0f : expf(score - shift));
            mass += prob;
            weights[i] =
                Convert::template Cast<float>(Convert::template Cast<T>(prob));
          }
#pragma unroll
          for (int step = 16; step; step >>= 1)
            mass += __shfl_down_sync(0xffffffffu, mass, step, 32);
          if (lane == 0) {
            prior_weight = maximum == next ? 1.0f : expf(maximum - next);
            tile_weight = shift == next ? 1.0f : expf(shift - next);
            denominator = denominator * prior_weight + mass * tile_weight;
          }
          maximum = next;
        }
        __syncthreads();
        float weighted[4] = {};
        for (size_t i = 0; i < tile_size; ++i) {
          const float weight = weights[i];
          if (weight == 0.0f) continue;
          float kv[4];
          load_key(table, indices[start + i], lane, kv);
          for (size_t j = 0; j < 4; ++j) weighted[j] += weight * kv[j];
        }
        for (size_t j = 0; j < 4; ++j) {
          accum[j] = accum[j] * prior_weight + weighted[j] * tile_weight;
        }
        __syncthreads();
      }
    }
    if constexpr (Split) {
      auto* tile = partial + (block * gridDim.y + blockIdx.y) * (kDim + 2);
      if (lane == 0) {
        tile[kDim] = maximum;
        tile[kDim + 1] = denominator;
      }
      for (size_t j = 0; j < 4; ++j) tile[j * kThreads + lane] = accum[j];
      __syncthreads();
      continue;
    }
    if (lane == 0 && denominator != 0.0f) {
      denominator += expf(sink[head] - maximum);
    }
    __syncthreads();
    for (size_t j = 0; j < 4; ++j) {
      out[block * kDim + j * kThreads + lane] = Convert::template Cast<T>(
          denominator ? accum[j] / denominator : 0.0f);
    }
    __syncthreads();
  }
}

// Merge independent 64-key tiles in original order. Account for the sink once.
template <class T>
__global__ void MergeTiles(const float* partial, const float* sink, T* out,
                           unsigned heads, unsigned tiles) {
  const unsigned block = blockIdx.x;
  float maximum = -INFINITY, mass = 0.0f, value = 0.0f;
  for (unsigned t = 0; t < tiles; ++t) {
    const float* tile = partial + (block * tiles + t) * (kDim + 2);
    if (tile[kDim + 1] == 0.0f) continue;
    const float next = fmaxf(maximum, tile[kDim]);
    const float old_scale = maximum == next ? 1.0f : expf(maximum - next);
    const float new_scale = tile[kDim] == next ? 1.0f : expf(tile[kDim] - next);
    mass = mass * old_scale + tile[kDim + 1] * new_scale;
    value = value * old_scale + tile[threadIdx.x] * new_scale;
    maximum = next;
  }
  if (mass) mass += expf(sink[block % heads] - maximum);
  out[block * kDim + threadIdx.x] =
      Caster<Device::Type::kIluvatar>::template Cast<T>(mass ? value / mass
                                                             : 0.0f);
}

#ifdef ILUVATAR_DSV4_CUINFER

// Build a dense list of valid slots into [SWA, compressed]. Only the
// indices move. Invalid entries (including empty C128 sentinels) must
// never turn into valid keys after applying the compressed-page offset.
static __global__ void MergeSlots(const int* main_ids, const int* main_len,
                                  int main_width, const int* extra_ids,
                                  const int* extra_len, int extra_width,
                                  int main_rows, int extra_rows, int* ids,
                                  int* lengths) {
  using Scan = cub::BlockScan<int, 256>;
  __shared__ typename Scan::TempStorage scan;
  const size_t row = blockIdx.x;
  const int width = main_width + extra_width;
  const int a = max(0, min(extra_width, extra_len[row]));
  const int b = max(0, min(main_width, main_len[row]));
  int count = 0;
  for (int first = 0; first < width; first += 256) {
    int j = first + threadIdx.x;
    int slot = -1;
    if (j < a) {
      const int index = extra_ids[row * extra_width + j];
      if (unsigned(index) < unsigned(extra_rows)) slot = main_rows + index;
    } else if (j < a + b) {
      const int index = main_ids[row * main_width + (j - a)];
      if (unsigned(index) < unsigned(main_rows)) slot = index;
    }
    int offset, valid;
    Scan(scan).ExclusiveSum(int(slot >= 0), offset, valid);
    if (slot >= 0) ids[row * width + count + offset] = slot;
    count += valid;
    __syncthreads();
  }
  if (!threadIdx.x) lengths[row] = count;
  for (int i = count + threadIdx.x; i < width; i += 256)
    ids[row * width + i] = -1;
}
#endif
}  // namespace v4_sparse_mla_detail

template <>
class Operator<DeepseekV4SparseMla, Device::Type::kIluvatar>
    : public DeepseekV4SparseMla {
 public:
  static bool supports(const Tensor q, const Tensor swa, const Tensor indices,
                       const Tensor lengths, const Tensor sink,
                       const std::optional<Tensor>& extra,
                       const std::optional<Tensor>& extra_indices,
                       const std::optional<Tensor>& extra_lengths,
                       int64_t extra_page_size, double scale,
                       const Tensor out) {
    using namespace v4_sparse_mla_detail;
    if (q.device().type() != Device::Type::kIluvatar || q.ndim() != 3 ||
        q.size(2) != kDim || !q.size(0) || !q.size(1) ||
        q.size(0) > std::numeric_limits<size_t>::max() / q.size(1) / kDim ||
        (q.dtype() != DataType::kBFloat16 && q.dtype() != DataType::kFloat32) ||
        out.dtype() != q.dtype() || out.shape() != q.shape() ||
        sink.dtype() != DataType::kFloat32 ||
        sink.shape() != Tensor::Shape{q.size(1)} || !std::isfinite(scale) ||
        scale <= 0.0 || scale > std::numeric_limits<float>::max() ||
        static_cast<bool>(extra) != static_cast<bool>(extra_indices) ||
        static_cast<bool>(extra) != static_cast<bool>(extra_lengths))
      return false;
    const auto valid = [&](const Tensor& t) {
      return t.device() == q.device() && t.IsContiguous();
    };
    const auto pages_valid = [&](const Tensor& p, const Tensor& ids,
                                 const Tensor& lens, size_t page_tokens) {
      return p.dtype() == DataType::kUInt8 && p.ndim() == 2 && p.size(0) > 0 &&
             p.size(1) >= page_tokens * 584 && p.size(1) % 2 == 0 &&
             ids.dtype() == DataType::kInt32 && ids.ndim() == 2 &&
             ids.size(0) == q.size(0) && ids.size(1) > 0 &&
             lens.dtype() == DataType::kInt32 &&
             lens.shape() == Tensor::Shape{q.size(0)} && valid(p) &&
             valid(ids) && valid(lens);
    };
#ifdef ILUVATAR_DSV4_CUINFER
    if (swa.ndim() == 2 && swa.size(1) == 1024) {
      // A flat BF16 cache has one 512-element KV vector per row.
      if (!extra || (extra_page_size != 64 && extra_page_size != 2) ||
          !pages_valid(*extra, *extra_indices, *extra_lengths,
                       extra_page_size) ||
          !pages_valid(swa, indices, lengths, 1) ||
          q.dtype() != DataType::kBFloat16 || q.size(1) != 8 ||
          q.size(0) > INT32_MAX || swa.size(0) > INT32_MAX ||
          indices.size(1) > 1024 || extra_indices->size(1) > 1024 ||
          extra->size(1) != size_t(extra_page_size) * 1024 ||
          extra->numel() >= swa.numel())
        return false;
      const auto main_bytes = swa.numel() - extra->numel();
      return valid(q) && valid(sink) && valid(out) &&
             main_bytes % (256 * 1024) == 0 &&
             static_cast<const uint8_t*>(swa.data()) + main_bytes ==
                 extra->data();
    }
#endif
    return valid(q) && valid(sink) && valid(out) &&
           pages_valid(swa, indices, lengths, 256) &&
           (!extra || ((extra_page_size == 64 || extra_page_size == 2) &&
                       pages_valid(*extra, *extra_indices, *extra_lengths,
                                   extra_page_size)));
  }

  Operator(const Tensor q, const Tensor swa, const Tensor indices,
           const Tensor lengths, const Tensor sink,
           const std::optional<Tensor> extra,
           const std::optional<Tensor> extra_indices,
           const std::optional<Tensor> extra_lengths, int64_t extra_page_size,
           double scale, Tensor out)
      : DeepseekV4SparseMla(q, swa, indices, lengths, sink, extra,
                            extra_indices, extra_lengths, extra_page_size,
                            scale, out) {
    if (!supports(q, swa, indices, lengths, sink, extra, extra_indices,
                  extra_lengths, extra_page_size, scale, out))
      throw std::invalid_argument(
          "DeepSeek V4 sparse MLA inputs are unsupported");
    if (swa.size(1) == 256 * 1024 || swa.size(1) == 1024) {
#ifdef ILUVATAR_DSV4_CUINFER
      if (q.dtype() != DataType::kBFloat16 ||
          (extra && extra->size(1) != size_t(extra_page_size) * 1024))
        throw std::invalid_argument(
            "CoreX DSV4 requires uniform BF16 pages and queries");
      auto args = arguments(swa, indices, lengths, sink, extra, extra_indices,
                            extra_lengths, extra_page_size, scale);
      constexpr auto bf = CUDA_R_16BF;
      // With a separate compressed cache, CoreX 4.5 can return different
      // values in the first rows of 24- or 32-query calls. Keep the whole
      // call (including ordinary and speculative decode) in the safe range.
      if (args.extra_ind) tile_size_ = kPagedDualTile;
      if (swa.size(1) == 1024) {
        tile_size_ = kFlatTile;
        const size_t words = q.size(0) * (1 + args.topk_main);
        index_bytes_ = (words * sizeof(int) + 255) & ~size_t(255);
      }
      const auto reserve = [&](size_t rows) {
        size_t bytes = 0;
        check(cuInferPageAttentionGetWorkspaceApi(
            bf, bf, rows, 1, q.size(1), 1, 512, args.page_block_size_main, bf,
            bf, args.topk_main + args.topk_extra, true, &args, &bytes,
            ATTENTION_TYPE_DSV4));
        workspace_bytes_ = std::max(workspace_bytes_, bytes);
      };
      reserve(std::min(q.size(0), tile_size_));
      if (q.size(0) > tile_size_ && q.size(0) % tile_size_)
        reserve(q.size(0) % tile_size_);
      workspace_bytes_ += index_bytes_;
      check(cuinferCreate(&handle_));
      return;
#else
      throw std::invalid_argument("BF16 cache requires ILUVATAR_DSV4_CUINFER");
#endif
    }
    parallel_queries_ = v4_sparse_mla_detail::device_partitions(q);
    if (q.dtype() == DataType::kBFloat16 && extra && q.size(0) <= 64 &&
        q.size(0) < size_t(parallel_queries_) && q.size(1) <= 8 &&
        indices.size(1) <= 128 && extra_indices->size(1) <= 512) {
      tiles_ = (indices.size(1) + 63) / 64 + (extra_indices->size(1) + 63) / 64;
      workspace_bytes_ = q.size(0) * q.size(1) * tiles_ *
                         (v4_sparse_mla_detail::kDim + 2) * sizeof(float);
    }
  }

  bool capture_safe() const override { return true; }
  size_t workspace_size_in_bytes() const override { return workspace_bytes_; }

  void operator()(const Tensor q, const Tensor swa, const Tensor indices,
                  const Tensor lengths, const Tensor sink,
                  const std::optional<Tensor> extra,
                  const std::optional<Tensor> extra_indices,
                  const std::optional<Tensor> extra_lengths,
                  int64_t extra_page_size, double scale,
                  Tensor out) const override {
    using namespace v4_sparse_mla_detail;
    if (!supports(q, swa, indices, lengths, sink, extra, extra_indices,
                  extra_lengths, extra_page_size, scale, out))
      throw std::invalid_argument("DeepSeek V4 sparse MLA inputs changed");
#ifdef ILUVATAR_DSV4_CUINFER
    if (handle_) {
      if (workspace_bytes_ &&
          (!workspace_ || workspace_size_in_bytes_ < workspace_bytes_))
        throw std::invalid_argument("Insufficient CoreX DSV4 workspace");
      auto args = arguments(swa, indices, lengths, sink, extra, extra_indices,
                            extra_lengths, extra_page_size, scale);
      args.workspace = workspace_;
      constexpr auto bf = CUDA_R_16BF;
      check(cuinferSetStream(handle_, static_cast<cudaStream_t>(stream_)));
      if (index_bytes_) {
        auto* ptr = static_cast<int*>(workspace_);
        auto* merged = ptr + q.size(0);
        const size_t extra_rows = extra->numel() / 1024;
        v4_sparse_mla_detail::MergeSlots<<<
            q.size(0), 256, 0, static_cast<cudaStream_t>(stream_)>>>(
            args.main_ind, args.main_len, indices.size(1),
            static_cast<const int*>(extra_indices->data()),
            static_cast<const int*>(extra_lengths->data()),
            extra_indices->size(1), swa.size(0) - extra_rows, extra_rows,
            merged, ptr);
        if (cudaGetLastError() != cudaSuccess)
          throw std::runtime_error("CoreX flat KV index merge failed");
        args.main_len = ptr;
        args.main_ind = merged;
        args.workspace = workspace_bytes_ == index_bytes_
                             ? nullptr
                             : static_cast<uint8_t*>(workspace_) + index_bytes_;
      }
      // Only the per-query tensors advance. Indices remain absolute slots
      // into the same paged main and compressed caches across tiles.
      const auto row_width = q.size(1) * 512;
      for (size_t first = 0; first < q.size(0); first += tile_size_) {
        const auto count = std::min(tile_size_, q.size(0) - first);
        auto tile = args;
        tile.main_len += first;
        tile.main_ind += first * args.topk_main;
        if (args.extra_len) {
          tile.extra_len += first;
          tile.extra_ind += first * args.topk_extra;
        }
        check(cuInferDSV4Attention(
            handle_,
            static_cast<__nv_bfloat16*>(out.data()) + first * row_width, bf,
            static_cast<const __nv_bfloat16*>(q.data()) + first * row_width, bf,
            count, 1, q.size(1), 1, 512, swa.data(),
            args.extra_len ? extra->data() : nullptr, bf, tile));
      }
      return;
    }
#endif
    auto first = pages_for(swa, indices, lengths, 256);
    auto second = extra ? pages_for(*extra, *extra_indices, *extra_lengths,
                                    extra_page_size)
                        : Pages{};
    const size_t blocks = q.size(0) * q.size(1);
    const auto launch = [&](auto tag) {
      using T = decltype(tag);
      if constexpr (std::is_same_v<T, float>) {
        AttendUnrounded<T>
            <<<static_cast<unsigned>(blocks < 65535 ? blocks : 65535), kThreads,
               0, static_cast<cudaStream_t>(stream_)>>>(
                static_cast<const T*>(q.data()),
                static_cast<const float*>(sink.data()), first, second,
                static_cast<T*>(out.data()), q.size(0), q.size(1),
                static_cast<float>(scale));
      } else if (tiles_) {
        if (!workspace_ || workspace_size_in_bytes_ < workspace_bytes_)
          throw std::invalid_argument("Insufficient split MLA workspace");
        const auto stream = static_cast<cudaStream_t>(stream_);
        auto* temp = static_cast<float*>(workspace_);
        Attend<T, true><<<dim3(blocks, tiles_), kThreads, 0, stream>>>(
            static_cast<const T*>(q.data()),
            static_cast<const float*>(sink.data()), first, second,
            static_cast<T*>(out.data()), q.size(0), q.size(1),
            static_cast<float>(scale), parallel_queries_, temp);
        MergeTiles<T><<<blocks, kDim, 0, stream>>>(
            temp, static_cast<const float*>(sink.data()),
            static_cast<T*>(out.data()), q.size(1), tiles_);
      } else {
        Attend<T><<<static_cast<unsigned>(blocks < 65535 ? blocks : 65535),
                    kThreads, 0, static_cast<cudaStream_t>(stream_)>>>(
            static_cast<const T*>(q.data()),
            static_cast<const float*>(sink.data()), first, second,
            static_cast<T*>(out.data()), q.size(0), q.size(1),
            static_cast<float>(scale), parallel_queries_);
      }
    };
    if (q.dtype() == DataType::kFloat32)
      launch(float{});
    else
      launch(__nv_bfloat16{});
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("DeepSeek V4 sparse MLA launch failed");
  }
#ifdef ILUVATAR_DSV4_CUINFER
  ~Operator() override {
    if (handle_) cuinferDestroy(handle_);
  }

 private:
  // Large prefill calls on CoreX 4.5 showed non-repeatable outputs for
  // identical inputs. Limit each submission, including partial final tiles.
  static constexpr size_t kQueryTile = 32;
  static constexpr size_t kPagedDualTile = 16;
  // With a single index list the CoreX kernel is repeatable up to 64 rows.
  static constexpr size_t kFlatTile = 64;
  size_t tile_size_ = kQueryTile, index_bytes_ = 0;
  cuinferHandle_t handle_{};
  static void check(cuinferStatus_t status) {
    if (status) throw std::runtime_error(cuinferGetErrorString(status));
  }
  static DSV4AttentionWithKVCacheArguments arguments(
      Tensor swa, Tensor indices, Tensor lengths, Tensor sink,
      std::optional<Tensor> extra, std::optional<Tensor> ids,
      std::optional<Tensor> lens, int64_t page, double scale) {
    DSV4AttentionWithKVCacheArguments a{};
    a.scale = scale;
    a.main_len = static_cast<int*>(lengths.data());
    a.main_ind = static_cast<int*>(indices.data());
    a.topk_main = indices.size(1);
    a.num_blocks_main = swa.size(0);
    a.page_block_size_main = 256;
    a.dsv4_sink = static_cast<float*>(sink.data());
    a.enable_cuda_graph = true;
    if (swa.size(1) == 1024) {
      a.topk_main += ids->size(1);
      a.page_block_size_main = 1;
      // MergeSlots already compacts valid absolute indices in cache order.
      // There is no second page list for cuInfer to gather.
      a.need_gather_indices = false;
    } else if (extra) {
      a.extra_len = static_cast<int*>(lens->data());
      a.extra_ind = static_cast<int*>(ids->data());
      a.topk_extra = ids->size(1);
      a.num_blocks_extra = extra->size(0);
      a.page_block_size_extra = page;
    }
    return a;
  }
#endif
 private:
  int parallel_queries_{};
  unsigned tiles_{};
  size_t workspace_bytes_{};
};

}  // namespace infini::ops

#endif
