#pragma once

#include <cnrt.h>

#include <cstddef>

namespace infini::ops::cambricon {

cnrtRet_t launch_staged_silu(cnrtQueue_t queue, cnrtDim3_t grid, const void *input,
                             void *out, std::size_t rows, std::size_t width);

} // namespace infini::ops::cambricon
