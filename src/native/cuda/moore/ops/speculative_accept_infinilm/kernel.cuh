#ifndef INFINI_OPS_MOORE_SPECULATIVE_ACCEPT_INFINILM_KERNEL_CUH_
#define INFINI_OPS_MOORE_SPECULATIVE_ACCEPT_INFINILM_KERNEL_CUH_

#include <musa_runtime.h>

namespace infini::ops::moore_speculative_accept_detail {

__global__ void Accept(const int64_t* draft, const int64_t* verified,
                       const int64_t* limits, size_t length, size_t width,
                       int64_t* out);

}  // namespace infini::ops::moore_speculative_accept_detail

#endif
