#pragma once
// Verified 64-head general path. Shared schedules and compact heads stay in bridge.hip.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cutlass/numeric_conversion_hip.h>
#include <stdexcept>

#include "bridge.hpp"
#include "gfx9/decode/combine/combine_hip.h"
#include "gfx9/decode/get_decoding_sched_meta/get_decoding_sched_meta_hip.h"
#include "gfx93/decode/sparse_fp8/splitkv_mla_hip.h"
#include "params_hip.h"

namespace infini::ops::hygon_flash_mla::compatible_decode64 {
namespace {
constexpr int kHeads = 64;
constexpr int kDimension = 512;

void check(hipError_t status) {
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

__global__ void pad_input(const uint16_t* query, const float* sink,
                          uint16_t* padded, float* padded_sink, int rows,
                          int heads) {
  const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t count = static_cast<size_t>(rows) * kHeads * kDimension;
  for (size_t i = index; i < count; i += gridDim.x * blockDim.x) {
    const size_t head = (i / kDimension) % kHeads;
    const size_t row = i / (kHeads * kDimension);
    padded[i] = head < heads
                    ? query[(row * heads + head) * kDimension + i % kDimension]
                    : 0;
  }
  if (index < kHeads) padded_sink[index] = index < heads ? sink[index] : 0.0f;
}

__global__ void unpad_output(const uint16_t* padded, uint16_t* output, int rows,
                             int heads) {
  const size_t count = static_cast<size_t>(rows) * heads * kDimension;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += gridDim.x * blockDim.x) {
    const size_t row = i / (heads * kDimension);
    output[i] = padded[row * kHeads * kDimension + i % (heads * kDimension)];
  }
}


// Small-query split reduction. Empty partitions have non-finite LSE and
// contribute no values; all buffers remain owned by the operator workspace.
__global__ void combine_fixed(const float* partial, const float* lse,
                              const float* sink, uint16_t* output,
                              int splits, int heads) {
  const int head = blockIdx.x % heads;
  const int row = blockIdx.x / heads;
  __shared__ float weights[4];
  if (threadIdx.x == 0) {
    float maximum = -INFINITY;
    for (int s = 0; s < splits; ++s) {
      const float value = lse[(row * splits + s) * heads + head];
      if (isfinite(value)) maximum = fmaxf(maximum, value);
    }
    float denominator = 0.0f;
    for (int s = 0; s < splits; ++s) {
      const float value = lse[(row * splits + s) * heads + head];
      weights[s] = isfinite(value) ? expf(value - maximum) : 0.0f;
      denominator += weights[s];
    }
    if (denominator > 0.0f) denominator += expf(sink[head] - maximum);
    for (int s = 0; s < splits; ++s)
      weights[s] = denominator > 0.0f ? weights[s] / denominator : 0.0f;
  }
  __syncthreads();
  for (int d = threadIdx.x; d < kDimension; d += blockDim.x) {
    float value = 0.0f;
    for (int s = 0; s < splits; ++s) {
      if (weights[s] != 0.0f)
        value += weights[s] * partial[((row * splits + s) * heads + head) * kDimension + d];
    }
    // Match the existing gfx936 FlashMLA final conversion policy.
    union { float value; uint32_t bits; } packed{value};
#if FLASH_MLA_BF16_TYPE == 1
    packed.bits += 0x8000u;
#endif
    output[(row * heads + head) * kDimension + d] = packed.bits >> 16;
  }
}


// Decode once per invocation into otherwise unused direct-I/O staging buffers.
// This repeats the pinned vendor conversion, including truncation to BF16.
__global__ void decode_pages(const uint8_t* input, uint16_t* output,
                             size_t tokens, int page_tokens, int page_stride) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= tokens * kDimension) return;
  const size_t token = i / kDimension;
  const int d = i % kDimension;
  const int row = token % page_tokens;
  const auto* page = input + (token / page_tokens) * page_stride;
  if (d >= 448) {
    output[i] = reinterpret_cast<const uint16_t*>(page + row * 576 + 448)[d - 448];
    return;
  }
  const uint8_t raw = page[row * 576 + d];
  float value;
#if defined(__gfx938__)
  const auto pair = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<uint32_t>(raw), false);
  value = pair[0];
#else
  const uint32_t w = static_cast<uint32_t>(raw) << 24;
  const uint32_t sign = w & 0x80000000u;
  const uint32_t nonsign = w & 0x7fffffffu;
  uint32_t shift = __clz(nonsign);
  shift = shift > 4 ? shift - 4 : 0;
  union { uint32_t bits; float value; } decoded{sign | ((nonsign << shift >> 4) + ((0x78 - shift) << 23))};
  value = decoded.value;
#endif
  union { uint32_t bits; float value; } scale{static_cast<uint32_t>(page[page_tokens * 576 + row * 8 + d / 64]) << 23};
  cutlass::NumericConverter<cutlass::bfloat16_t, float, cutlass::FloatRoundStyle::round_toward_zero> convert;
  output[i] = convert(value * scale.value).storage;
}

bool overlaps(const void* first, size_t first_bytes, const void* second,
              size_t second_bytes) {
  if (!first || !second || !first_bytes || !second_bytes) return false;
  const auto a = reinterpret_cast<uintptr_t>(first);
  const auto b = reinterpret_cast<uintptr_t>(second);
  return a <= b ? b - a < first_bytes : a - b < second_bytes;
}

bool direct_io_supported(const Arguments& a, size_t query_bytes) {
  if (a.heads != kHeads || reinterpret_cast<uintptr_t>(a.query) % 16 ||
      reinterpret_cast<uintptr_t>(a.output) % 16 ||
      overlaps(a.output, query_bytes, a.query, query_bytes) ||
      overlaps(a.output, query_bytes, a.sink, kHeads * sizeof(float)) ||
      overlaps(a.output, query_bytes, a.workspace, a.workspace_bytes))
    return false;
  for (const auto& pages : {a.swa, a.extra}) {
    if (!pages.data) continue;
    if (pages.blocks < 0 || pages.page_stride < 0 || pages.index_width < 0 ||
        overlaps(a.output, query_bytes, pages.data,
                 static_cast<size_t>(pages.blocks) * pages.page_stride) ||
        overlaps(a.output, query_bytes, pages.indices,
                 static_cast<size_t>(a.rows) * pages.index_width *
                     sizeof(int32_t)) ||
        overlaps(a.output, query_bytes, pages.lengths,
                 static_cast<size_t>(a.rows) * sizeof(int32_t)))
      return false;
  }
  return true;
}

class Workspace {
 public:
  explicit Workspace(void* data) : next_(reinterpret_cast<uintptr_t>(data)) {}

  template <class T>
  T* take(size_t count) {
    next_ = (next_ + 255) & ~uintptr_t(255);
    auto* result = reinterpret_cast<T*>(next_);
    next_ += count * sizeof(T);
    return result;
  }

 private:
  uintptr_t next_;
};
}  // namespace

void run(const Arguments& a) {
  if (!a.workspace || a.workspace_bytes < workspace_bytes(a.rows, a.partitions))
    throw std::invalid_argument("FlashMLA workspace is too small");
  Workspace work(a.workspace);
  const size_t query_count = static_cast<size_t>(a.rows) * kHeads;
  const size_t split_count =
      static_cast<size_t>(a.rows + a.partitions) * kHeads;
  auto* query = work.take<cutlass::bfloat16_t>(query_count * kDimension);
  auto* output = work.take<cutlass::bfloat16_t>(query_count * kDimension);
  auto* decoded_main = query;
  auto* decoded_extra = output;
  auto* sink = work.take<float>(kHeads);
  auto* lse = work.take<float>(query_count);
  auto* lse_accum = work.take<float>(split_count);
  auto* out_accum = work.take<float>(split_count * kDimension);
  auto* metadata = work.take<DecodingSchedMeta>(a.partitions);
  auto* splits = work.take<int>(a.rows + 1);
  // Keep the existing workspace layout and fallback for aliases or unaligned
  // views.
  const bool direct_io =
      direct_io_supported(a, query_count * kDimension * sizeof(uint16_t));
  if (direct_io) {
    query = reinterpret_cast<cutlass::bfloat16_t*>(const_cast<void*>(a.query));
    output = reinterpret_cast<cutlass::bfloat16_t*>(a.output);
    sink = const_cast<float*>(a.sink);
  }
  const auto stream = static_cast<hipStream_t>(a.stream);
  const unsigned grid =
      std::min<size_t>((query_count * kDimension + 255) / 256, 65535);
  if (!direct_io) {
    pad_input<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(a.query), a.sink,
        reinterpret_cast<uint16_t*>(query), sink, a.rows, a.heads);
    check(hipGetLastError());
  }

  SparseAttnDecodeParams p{};
  p.b = a.rows;
  p.s_q = 1;
  p.h_q = kHeads;
  p.h_kv = 1;
  p.d_qk = kDimension;
  p.d_v = kDimension;
  p.sm_scale = a.scale;
  p.sm_scale_div_log2 = a.scale * 1.4426950408889634f;
  p.num_blocks = a.swa.blocks;
  p.page_block_size = a.swa.page_tokens;
  p.topk = a.swa.index_width;
  p.model_type = ModelType::MODEL1;
  p.q = query;
  p.kv = reinterpret_cast<cutlass::bfloat16_t*>(const_cast<void*>(a.swa.data));
  p.indices = const_cast<int32_t*>(a.swa.indices);
  p.topk_length = const_cast<int32_t*>(a.swa.lengths);
  p.attn_sink = sink;
  p.lse = lse;
  p.out = output;
  p.stride_q_b = kHeads * kDimension;
  p.stride_q_s_q = kHeads * kDimension;
  p.stride_q_h_q = kDimension;
  p.stride_kv_block = a.swa.page_stride;
  p.stride_kv_row = 584;
  p.stride_indices_b = a.swa.index_width;
  p.stride_indices_s_q = a.swa.index_width;
  p.stride_lse_b = kHeads;
  p.stride_lse_s_q = kHeads;
  p.stride_o_b = kHeads * kDimension;
  p.stride_o_s_q = kHeads * kDimension;
  p.stride_o_h_q = kDimension;
  p.extra_num_blocks = a.extra.blocks;
  p.extra_page_block_size = a.extra.page_tokens;
  p.extra_topk = a.extra.index_width;
  p.extra_kv =
      reinterpret_cast<cutlass::bfloat16_t*>(const_cast<void*>(a.extra.data));
  p.extra_indices = const_cast<int32_t*>(a.extra.indices);
  p.extra_topk_length = const_cast<int32_t*>(a.extra.lengths);
  p.stride_extra_kv_block = a.extra.page_stride;
  p.stride_extra_kv_row = 584;
  p.stride_extra_indices_b = a.extra.index_width;
  p.stride_extra_indices_s_q = a.extra.index_width;
  p.stream = stream;
  p.num_sm_parts = a.partitions;
  p.tile_scheduler_metadata_ptr = metadata;
  p.num_splits_ptr = splits;
  p.lse_accum = lse_accum;
  p.o_accum = out_accum;
  p.stride_lse_accum_split = kHeads;
  p.stride_lse_accum_s_q = kHeads;
  p.stride_o_accum_split = kHeads * kDimension;
  p.stride_o_accum_s_q = kHeads * kDimension;
  p.stride_o_accum_h_q = kDimension;
  // A partition owns one full query; the kernel reads changing lengths itself.
  const int fixed_splits = a.rows <= 8 && a.extra.data &&
      static_cast<size_t>(a.rows) * 4 <= static_cast<size_t>(a.rows) + a.partitions ? 4 : 1;
  p.num_sm_parts = a.rows * fixed_splits;
  p.tile_scheduler_metadata_ptr = nullptr;
  p.num_splits_ptr = nullptr;
  const size_t main_tokens = static_cast<size_t>(a.swa.blocks) * a.swa.page_tokens;
  const size_t extra_tokens = static_cast<size_t>(a.extra.blocks) * a.extra.page_tokens;
  // Workspace capacity and direct-I/O eligibility are explicit. No cached
  // content or device-side length is used to select this optimization.
  if (direct_io && a.rows >= 128 && main_tokens <= query_count && extra_tokens <= query_count) {
    decode_pages<<<(main_tokens * kDimension + 255) / 256, 256, 0, stream>>>(
        static_cast<const uint8_t*>(a.swa.data), reinterpret_cast<uint16_t*>(decoded_main),
        main_tokens, a.swa.page_tokens, a.swa.page_stride);
    check(hipGetLastError());
    p.kv = decoded_main;
    p.stride_kv_row = 1024;
    p.stride_kv_block = a.swa.page_tokens * 1024;
    if (a.extra.data) {
      decode_pages<<<(extra_tokens * kDimension + 255) / 256, 256, 0, stream>>>(
          static_cast<const uint8_t*>(a.extra.data), reinterpret_cast<uint16_t*>(decoded_extra),
          extra_tokens, a.extra.page_tokens, a.extra.page_stride);
      check(hipGetLastError());
      p.extra_kv = decoded_extra;
      p.stride_extra_kv_row = 1024;
      p.stride_extra_kv_block = a.extra.page_tokens * 1024;
    }
  }
  gfx93::decode::sparse_fp8::run_flash_splitkv_mla_fp8_sparse_kernel<
      ModelType::MODEL1, kHeads>(p);
  if (fixed_splits > 1) {
    combine_fixed<<<a.rows * kHeads, 256, 0, stream>>>(
        out_accum, lse_accum, sink, reinterpret_cast<uint16_t*>(output), fixed_splits, kHeads);
    check(hipGetLastError());
  }

  if (!direct_io) {
    unpad_output<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(output),
        static_cast<uint16_t*>(a.output), a.rows, a.heads);
    check(hipGetLastError());
  }
}

}  // namespace infini::ops::hygon_flash_mla
