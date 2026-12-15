#ifndef INFINI_OPS_MOORE_EMBEDDING_KERNEL_CUH_
#define INFINI_OPS_MOORE_EMBEDDING_KERNEL_CUH_

#include <musa_runtime.h>

#include <cstddef>

namespace infini::ops {

namespace moore_embedding_detail {
template <typename T, typename Index>
__global__ void Gather(const Index* input, const T* weight, T* out,
                       size_t hidden, size_t vocab, ptrdiff_t row_stride,
                       ptrdiff_t column_stride) {
  const auto row = static_cast<size_t>(blockIdx.x);
  const auto index = input[row];
  if (index < 0 || static_cast<size_t>(index) >= vocab) return;
  for (size_t column = threadIdx.x; column < hidden; column += blockDim.x)
    out[row * hidden + column] =
        weight[index * row_stride + column * column_stride];
}
}  // namespace moore_embedding_detail

}  // namespace infini::ops

#endif
