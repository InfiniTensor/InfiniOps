#include "kernel.cuh"

namespace infini::ops {

namespace moore_copy_detail {
__global__ void Rows16(const unsigned short* input, unsigned short* out,
                       size_t columns, ptrdiff_t input_row,
                       ptrdiff_t input_batch, ptrdiff_t out_row,
                       ptrdiff_t out_batch) {
  const auto col =
      static_cast<ptrdiff_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (static_cast<size_t>(col) >= columns) return;
  out[blockIdx.y * out_row + blockIdx.z * out_batch + col] =
      input[blockIdx.y * input_row + blockIdx.z * input_batch + col];
}

__global__ void Rows(const uint4* input, uint4* out, size_t columns,
                     ptrdiff_t input_row, ptrdiff_t input_batch,
                     ptrdiff_t out_row, ptrdiff_t out_batch, size_t rows,
                     size_t column_blocks, ptrdiff_t input_stride,
                     ptrdiff_t out_stride) {
  size_t column_block = blockIdx.x;
  size_t row_block = 0;
  if (rows > 1) {
    row_block = column_blocks == 1 ? blockIdx.x : blockIdx.x / column_blocks;
    column_block -= row_block * column_blocks;
  }
  const auto column = static_cast<ptrdiff_t>(column_block * blockDim.x + threadIdx.x);
  const auto row = static_cast<ptrdiff_t>(row_block * blockDim.y + threadIdx.y);
  if (static_cast<size_t>(column) >= columns || static_cast<size_t>(row) >= rows)
    return;
  out[blockIdx.y * out_row + blockIdx.z * out_batch + row * out_stride + column] =
      input[blockIdx.y * input_row + blockIdx.z * input_batch + row * input_stride + column];
}
}  // namespace moore_copy_detail

}  // namespace infini::ops
