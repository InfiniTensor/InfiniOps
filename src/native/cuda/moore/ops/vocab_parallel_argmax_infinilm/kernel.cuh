#ifndef INFINI_OPS_MOORE_VOCAB_PARALLEL_ARGMAX_INFINILM_KERNEL_CUH_
#define INFINI_OPS_MOORE_VOCAB_PARALLEL_ARGMAX_INFINILM_KERNEL_CUH_

#include <musa_runtime.h>

#include <cstdint>

namespace infini::ops::moore_vocab_parallel_argmax_detail {

__global__ void Pack(const float* logits, const int64_t* indices, size_t rows,
                     size_t width, size_t ranks, size_t rank, float2* pairs);

__global__ void Select(const float2* pairs, size_t rows, size_t ranks,
                       int64_t width, int64_t* out);

}  // namespace infini::ops::moore_vocab_parallel_argmax_detail

#endif
