#pragma once

#include <cnrt.h>
#include <cstddef>

namespace infini::ops::cambricon {
inline constexpr std::size_t kResidentRmsWidth = 8192;
cnrtRet_t launch_resident_rms(cnrtDim3_t dim, cnrtFunctionType_t type, cnrtQueue_t stream, float *input,
                              float *residual, const float *weight, std::size_t rows,
                              std::size_t width, float epsilon);
} // namespace infini::ops::cambricon
