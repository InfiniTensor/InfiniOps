#ifndef INFINI_OPS_MOORE_COPY_KERNEL_CUH_
#define INFINI_OPS_MOORE_COPY_KERNEL_CUH_

#include <musa_runtime.h>

#include <cstddef>

namespace infini::ops {

namespace moore_copy_detail {

__global__ void Rows16(const unsigned short* input, unsigned short* out,
                       size_t columns, ptrdiff_t input_row,
                       ptrdiff_t input_batch, ptrdiff_t out_row,
                       ptrdiff_t out_batch);

__global__ void Rows(const uint4* input, uint4* out, size_t columns,
                     ptrdiff_t input_row, ptrdiff_t input_batch,
                     ptrdiff_t out_row, ptrdiff_t out_batch, size_t rows,
                     size_t column_blocks, ptrdiff_t input_stride,
                     ptrdiff_t out_stride);

}  // namespace moore_copy_detail

}  // namespace infini::ops

#endif
