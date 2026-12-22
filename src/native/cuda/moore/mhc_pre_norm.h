#ifndef INFINI_OPS_MOORE_MHC_PRE_NORM_H_
#define INFINI_OPS_MOORE_MHC_PRE_NORM_H_
#include <musa_runtime.h>

#include <cstddef>

namespace infini::ops::mhc_detail {
void LaunchPreNorm(const float* mul, const float* squares, const float* scale,
                   const float* base, const void* residual, const void* weight,
                   void* out, float* post, float* comb, size_t tokens,
                   size_t hidden, int splits, float rms_eps, float hc_eps,
                   int iters, float norm_eps, musaStream_t stream,
                   uint8_t* packed, float* packed_scales);
}
#endif
