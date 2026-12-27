#ifndef INFINI_OPS_MOORE_FP8_MQA_QUERY_INFINILM_KERNEL_CUH_
#define INFINI_OPS_MOORE_FP8_MQA_QUERY_INFINILM_KERNEL_CUH_

#include <musa_bf16.h>
#include <musa_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infini::ops::moore_fp8_mqa_query_detail {

__global__ void Prepare(const __mt_bfloat16* input, const int64_t* positions,
                        const float* cache, const float* projection,
                        const float* factors, size_t count, size_t heads,
                        size_t rot_dim, size_t stride, uint8_t* query,
                        float* weights);

}  // namespace infini::ops::moore_fp8_mqa_query_detail

#endif
