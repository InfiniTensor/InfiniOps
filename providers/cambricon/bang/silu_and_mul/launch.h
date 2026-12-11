#pragma once
#include <cnrt.h>
#include <cstddef>

namespace infini::ops::cambricon {
template <class Storage>
void LaunchSiluAndMulFp32(cnrtQueue_t queue, cnrtDim3_t grid,
                         const void *input, void *out, void *workspace,
                         const std::size_t *shape, const std::ptrdiff_t *input_strides,
                         const std::ptrdiff_t *out_strides, int rank,
                         std::size_t elements, std::size_t width, bool contiguous);
}
