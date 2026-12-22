#ifndef INFINI_OPS_MOORE_MOE_SILU_AND_MUL_QUANT_KERNEL_CUH_
#define INFINI_OPS_MOORE_MOE_SILU_AND_MUL_QUANT_KERNEL_CUH_

#include <musa_bf16.h>
#include <musa_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infini::ops::moore_moe_silu_and_mul_quant_detail {

__global__ void FinishGateActivated(const float* products, const float* as,
                                    const float* ws, const float* shared_ws,
                                    const int32_t* ids, const float* weights,
                                    float limit, uint8_t* bytes, float* scales);

__global__ void QuantizeDense256(const __mt_bfloat16* input,
                                 const float* weights, int num_routes, int rows,
                                 float limit, uint8_t* out, float* scales);

__global__ void Quantize(const __mt_bfloat16* input, const float* weights,
                         const int32_t* sorted, const int32_t* total,
                         int64_t num_routes, size_t rows, size_t hidden,
                         float limit, uint8_t* out, float* scales);

}  // namespace infini::ops::moore_moe_silu_and_mul_quant_detail

#endif
