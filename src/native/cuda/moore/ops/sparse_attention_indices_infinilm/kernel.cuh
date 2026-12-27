#ifndef INFINI_OPS_MOORE_SPARSE_ATTENTION_INDICES_INFINILM_KERNEL_CUH_
#define INFINI_OPS_MOORE_SPARSE_ATTENTION_INDICES_INFINILM_KERNEL_CUH_

#include <musa_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infini::ops::moore_sparse_attention_indices_detail {

struct Request {
  const int32_t* compressed;

  int32_t *raw, *extra, *raw_lengths, *extra_lengths;

  size_t tokens, selected, extra_width;

  int64_t start, raw_offset, extra_offset, raw_capacity;
};

struct Requests {
  Request items[32];
};

__global__ void Build(const int32_t* compressed, int32_t* out, size_t tokens,
                      size_t width, size_t selected, int64_t start,
                      int64_t window, int64_t ratio, int64_t raw_offset,
                      int64_t extra_offset, int64_t raw_capacity);

__global__ void BuildSlots(const int32_t* compressed, const int32_t* starts,
                           const int32_t* slots, int64_t window, int64_t ratio,
                           int64_t raw_capacity, int64_t compressed_stride,
                           uint32_t tokens, size_t selected, size_t extra_width,
                           int64_t batch_stride, int64_t token_stride,
                           int32_t* raw, int32_t* extra, int32_t* raw_lengths,
                           int32_t* extra_lengths, int64_t* write_slots);

__global__ void BuildMany(Requests requests, int64_t window, int64_t ratio);

}  // namespace infini::ops::moore_sparse_attention_indices_detail

#endif
