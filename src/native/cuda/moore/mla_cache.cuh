// Adapted from MooreThreads/vllm-musa
// bcf809f97acc40abb5d23b79b3bae0e1ea33259b,
// csrc/musa/attention/deepseek_v4_cache_store.mu and
// deepseek_v4_cache_utils.mu. Apache-2.0: LICENSE. Retain MODEL1 page offsets
// and group-64 quantization.
#ifndef INFINI_OPS_MOORE_MLA_CACHE_CUH_
#define INFINI_OPS_MOORE_MLA_CACHE_CUH_

#include <musa_bf16.h>
#include <musa_fp8.h>
#include <musa_runtime.h>

#include "native/cuda/moore/low_precision.cuh"

namespace infini::ops::moore_mla_cache_detail {
static __device__ void StoreRow(const __mt_bfloat16* input,
                                const int64_t* slots, size_t pages,
                                size_t page_size, size_t page_stride,
                                uint8_t* cache, size_t token) {
  const int64_t slot = slots[token];
  if (slot < 0 || static_cast<size_t>(slot) >= pages * page_size) return;
  auto* page = cache + slot / page_size * page_stride;
  auto* values = page + slot % page_size * 576;
  auto* scales = page + page_size * 576 + slot % page_size * 8;
  const auto* row = input + token * 512;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (warp < 7) {
    const int dim = warp * 64 + lane * 2;
    const float x0 = __bfloat162float(row[dim]);
    const float x1 = __bfloat162float(row[dim + 1]);
    float maximum = fmaxf(fabsf(x0), fabsf(x1));
    for (int step = 16; step; step /= 2)
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, step));
    const int exponent =
        static_cast<int>(ceilf(log2f(fmaxf(maximum, 1e-4f) / 448.0f)));
    const float inverse = exp2f(-exponent);
    const uint8_t q0 =
        __mt_fp8_e4m3(fminf(fmaxf(x0 * inverse, -448.0f), 448.0f)).__x;
    const uint8_t q1 =
        __mt_fp8_e4m3(fminf(fmaxf(x1 * inverse, -448.0f), 448.0f)).__x;
    reinterpret_cast<uint16_t*>(values + warp * 64)[lane] =
        static_cast<uint16_t>(q0) | (static_cast<uint16_t>(q1) << 8);
    if (!lane)
      scales[warp] = static_cast<uint8_t>(max(0, min(255, exponent + 127)));
  } else {
    if (!lane) scales[7] = 0;
    reinterpret_cast<uint32_t*>(values + 448)[lane] =
        reinterpret_cast<const uint32_t*>(row + 448)[lane];
  }
}

static __global__ void Store(const __mt_bfloat16* input, const int64_t* slots,
                             size_t pages, size_t page_size, size_t page_stride,
                             uint8_t* cache) {
  StoreRow(input, slots, pages, page_size, page_stride, cache, blockIdx.x);
}

struct StoreRequest {
  const __mt_bfloat16* input;
  const int64_t* slots;
  uint8_t* cache;
  size_t tokens, pages, page_size, stride;
};
struct Stores {
  StoreRequest requests[64];
};
static __global__ void StoreMany(Stores stores) {
  const auto s = stores.requests[blockIdx.y];
  if (blockIdx.x < s.tokens)
    StoreRow(s.input, s.slots, s.pages, s.page_size, s.stride, s.cache,
             blockIdx.x);
}

static __global__ void Gather(const uint8_t* cache, const int64_t* slots,
                              size_t pages, size_t page_size,
                              size_t page_stride, __mt_bfloat16* out) {
  const size_t token = blockIdx.x;
  const int64_t slot = slots[token];
  auto* row = out + token * 512;
  if (slot < 0 || static_cast<size_t>(slot) >= pages * page_size) {
    for (int dim = threadIdx.x; dim < 512; dim += blockDim.x)
      row[dim] = __float2bfloat16(0);
    return;
  }
  const auto* page = cache + slot / page_size * page_stride;
  const auto* values = page + slot % page_size * 576;
  const auto* scales = page + page_size * 576 + slot % page_size * 8;
  for (int dim = threadIdx.x; dim < 512; dim += blockDim.x) {
    if (dim < 448) {
      row[dim] =
          __float2bfloat16(moore_low_precision::DecodeE4m3(values[dim]) *
                           moore_low_precision::DecodeE8m0(scales[dim / 64]));
    } else {
      row[dim] =
          reinterpret_cast<const __mt_bfloat16*>(values + 448)[dim - 448];
    }
  }
}
}  // namespace infini::ops::moore_mla_cache_detail
#endif
