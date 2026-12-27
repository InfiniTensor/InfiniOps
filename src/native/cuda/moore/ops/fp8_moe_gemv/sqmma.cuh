#ifndef INFINI_OPS_MOORE_FP8_MOE_GEMV_SQMMA_CUH_
#define INFINI_OPS_MOORE_FP8_MOE_GEMV_SQMMA_CUH_

#include <musa_bf16.h>
#include <musa_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infini::ops::moore_fp8_moe_sqmma_detail {

__global__ void CountAndPrefix(const int32_t* ids, size_t routes,
                               int32_t* sorted, size_t rows, int32_t* experts,
                               int32_t* total, int num_experts);

__global__ void RoutedSqmma(const uint8_t* a, const uint8_t* w, const float* as,
                            const float* ws, const int32_t* sorted,
                            const int32_t* experts, const int32_t* total,
                            __mt_bfloat16* out, int n, int k, int routes,
                            int topk, int shared_rows = 0,
                            const uint8_t* shared_w = nullptr,
                            const float* shared_ws = nullptr,
                            int shared_offset = 0);

__global__ void DirectGateProducts(const uint8_t* a, const uint8_t* w,
                                   const int32_t* ids, const uint8_t* shared_w,
                                   float* products);
__global__ void DirectDown(const uint8_t* a, const uint8_t* w, const float* as,
                           const float* ws, const int32_t* ids,
                           const uint8_t* shared_w, const float* shared_ws,
                           __mt_bfloat16* out);
}  // namespace infini::ops::moore_fp8_moe_sqmma_detail
#endif
