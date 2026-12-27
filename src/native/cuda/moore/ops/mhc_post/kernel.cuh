#ifndef INFINI_OPS_MOORE_MHC_POST_KERNEL_CUH_
#define INFINI_OPS_MOORE_MHC_POST_KERNEL_CUH_

#include <musa_bf16.h>
#include <musa_runtime.h>

#include <cstdint>

namespace infini::ops {

namespace moore_mhc_post_detail {

__global__ void PostPacked(const __mt_bfloat16* input,
                           const __mt_bfloat16* residual, const float* post,
                           const float* comb, __mt_bfloat16* out,
                           size_t hidden);

__global__ void Post(const __mt_bfloat16* input, const __mt_bfloat16* residual,
                     const float* post, const float* comb, __mt_bfloat16* out,
                     size_t hidden);

}  // namespace moore_mhc_post_detail

}  // namespace infini::ops

#endif
