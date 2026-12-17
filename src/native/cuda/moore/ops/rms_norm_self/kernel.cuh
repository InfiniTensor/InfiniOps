#ifndef INFINI_OPS_MOORE_RMS_NORM_SELF_KERNEL_CUH_
#define INFINI_OPS_MOORE_RMS_NORM_SELF_KERNEL_CUH_

#include <musa_bf16.h>
#include <musa_runtime.h>

namespace infini::ops {

namespace moore_rms_norm_self_detail {

__global__ void WarpNormalize(const __mt_bfloat16* input, __mt_bfloat16* out,
                              size_t rows, size_t dim, float eps);

__global__ void Normalize(const __mt_bfloat16* input, __mt_bfloat16* out,
                          size_t dim, float eps);

}  // namespace moore_rms_norm_self_detail

}  // namespace infini::ops

#endif
