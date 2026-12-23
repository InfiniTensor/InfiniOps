#pragma once

#include "../../copy/rows.h"

namespace infini::ops::cuda_style {

// The provider qualifies nonzero block dimensions, grid limits and storage type.
template <class Word>
__global__ void copy_rows_kernel(Word *__restrict__ dst, const Word *__restrict__ src,
                                 movement::CopyRows layout) {
  const std::size_t col = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t row = std::size_t(blockIdx.y) * blockDim.y + threadIdx.y;
  if (row < layout.rows && col < layout.width)
    dst[row * layout.dst_pitch + col] = src[row * layout.src_pitch + col];
}

template <class Word, class Stream>
inline void launch_copy_rows(movement::CopyRows layout, dim3 block, Stream stream,
                             const Tensor &input, const Tensor &out) {
  const dim3 grid((layout.width - 1) / block.x + 1, (layout.rows - 1) / block.y + 1);
  copy_rows_kernel<Word><<<grid, block, 0, stream>>>(
      static_cast<Word *>(const_cast<void *>(out.data())),
      static_cast<const Word *>(input.data()), layout);
}

} // namespace infini::ops::cuda_style
