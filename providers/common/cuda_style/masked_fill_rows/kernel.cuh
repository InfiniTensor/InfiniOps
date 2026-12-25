// Adapted from InfiniTensor/InfiniOps 4d32ac426fa190d467584be3139753c43ff393dd.
#ifndef INFINI_OPS_CUDA_MASKED_FILL_ROWS_KERNEL_CUH_
#define INFINI_OPS_CUDA_MASKED_FILL_ROWS_KERNEL_CUH_

#include <cstdint>

#include "data_type.h"

namespace infini::ops {

// Selected rows pass through unchanged. Other rows use the fill value.
// The input layout is [rows, width] and
// `live` is per row.
//
// A row's width that is a power of two (the usual top-k) makes the row a
// shift of the element index; any other width takes the kernel that divides.
//
// `out` may be `ids` for in-place masking. The two are
// therefore not `__restrict__`. Every thread reads its element before it
// writes the same one, so the in-place call is well defined.
namespace masked_fill_rows_detail {

template <typename Index>
__device__ __forceinline__ void SelectOrFill(const Index* ids,
                                          const int8_t* __restrict__ live,
                                          Index mask, int64_t row, int64_t i,
                                          Index* out) {
  // Both are read before the flag selects: a load that waits for the flag
  // would cost a second memory latency.
  const Index route = ids[i];
  const int8_t flag = live[row];
  out[i] = flag != 0 ? route : mask;
}

}  // namespace masked_fill_rows_detail

template <Device::Type kDevice, typename Index>
__global__ void MaskedFillRowsKernel(const Index* ids,
                                       const int8_t* __restrict__ live,
                                       Index mask, int shift, Index* out,
                                       int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                    static_cast<int64_t>(threadIdx.x);
  if (i >= n) return;
  masked_fill_rows_detail::SelectOrFill(ids, live, mask, i >> shift, i, out);
}

template <Device::Type kDevice, typename Index>
__global__ void MaskedFillRowsByDivisionKernel(
    const Index* ids, const int8_t* __restrict__ live, Index mask,
    int64_t width, Index* out, int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                    static_cast<int64_t>(threadIdx.x);
  if (i >= n) return;
  masked_fill_rows_detail::SelectOrFill(ids, live, mask, i / width, i, out);
}

}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_MASKED_FILL_ROWS_KERNEL_CUH_
