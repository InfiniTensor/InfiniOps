#ifndef INFINI_OPS_MOORE_FP8_MQA_LOGITS_KERNEL_CUH_
#define INFINI_OPS_MOORE_FP8_MQA_LOGITS_KERNEL_CUH_

#include <musa_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infini::ops::moore_fp8_mqa_logits_detail {
__global__ void Logits(const uint8_t* q, const uint8_t* kv, const float* scales,
                       const float* weights, const int32_t* start,
                       const int32_t* end, int heads, size_t columns,
                       size_t out_width, bool compressed, bool clean_logits,
                       size_t out_stride, float* out);
}  // namespace infini::ops::moore_fp8_mqa_logits_detail
#endif
