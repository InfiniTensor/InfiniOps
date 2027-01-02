#ifndef INFINI_OPS_CUDA_COPY_KERNEL_CUH_
#define INFINI_OPS_CUDA_COPY_KERNEL_CUH_

#include <cstddef>

#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {

template <typename T, unsigned int block_size>
__global__ void CopyKernel(T* __restrict__ out, const T* __restrict__ input,
                           const size_t* __restrict__ out_shape,
                           const size_t* __restrict__ input_shape,
                           const ptrdiff_t* __restrict__ out_strides,
                           const ptrdiff_t* __restrict__ input_strides,
                           size_t output_size, size_t ndim, bool out_contiguous,
                           bool input_contiguous) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < output_size) {
    size_t out_idx =
        out_contiguous ? idx : IndexToOffset(idx, ndim, out_shape, out_strides);
    size_t input_idx =
        input_contiguous ? idx
                         : IndexToOffset(idx, ndim, input_shape, input_strides);
    out[out_idx] = input[input_idx];
  }
}

static __global__ void CopyContiguousU4Kernel(uint4* __restrict__ out,
                                              const uint4* __restrict__ input,
                                              size_t nvec) {
  const size_t start =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = start; i < nvec; i += step) {
    out[i] = input[i];
  }
}

// Fast 128-bit row copy when innermost dim is contiguous & 16B-aligned
// (matches static HND decode K/V write: [H_kv, 1, D] -> strided slot).
static __global__ void CopyRowsU4Kernel(uint4* __restrict__ out,
                                        const uint4* __restrict__ input,
                                        size_t row_u4, size_t n_rows,
                                        ptrdiff_t out_row_u4_stride,
                                        ptrdiff_t in_row_u4_stride) {
  const size_t row = blockIdx.x;
  if (row >= n_rows) return;
  uint4* dst = out + static_cast<ptrdiff_t>(row) * out_row_u4_stride;
  const uint4* src = input + static_cast<ptrdiff_t>(row) * in_row_u4_stride;
  for (size_t i = threadIdx.x; i < row_u4; i += blockDim.x) {
    dst[i] = src[i];
  }
}

}  // namespace infini::ops

#endif
