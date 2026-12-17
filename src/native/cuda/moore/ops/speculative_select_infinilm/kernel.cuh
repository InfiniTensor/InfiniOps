#ifndef INFINI_OPS_MOORE_SPECULATIVE_SELECT_INFINILM_KERNEL_CUH_
#define INFINI_OPS_MOORE_SPECULATIVE_SELECT_INFINILM_KERNEL_CUH_

#include <musa_runtime.h>

namespace infini::ops::moore_speculative_select_detail {

__global__ void Select(const int64_t* accepted, const int64_t* sampled,
                       const uint16_t* hidden, size_t length, size_t width,
                       int64_t* next, int64_t* seed, uint16_t* out);

}  // namespace infini::ops::moore_speculative_select_detail

#endif
