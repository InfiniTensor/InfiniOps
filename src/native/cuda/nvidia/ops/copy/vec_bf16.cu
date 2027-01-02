#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace infini::ops::nvidia_copy_detail {

struct InnerRowLayout {
  int ndim = 0;  // outer dims (excluding innermost contiguous dim)
  int64_t shape[8]{};
  int64_t in_row_strides_u4[8]{};
  int64_t out_row_strides_u4[8]{};
};

namespace {

__global__ void CopyContiguousU4Kernel(const uint4* __restrict__ src,
                                       uint4* __restrict__ dst,
                                       std::size_t nvec) {
  const std::size_t start =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = start; i < nvec; i += step) {
    dst[i] = src[i];
  }
}

__global__ void CopyInnerRowU4Kernel(const uint4* __restrict__ src,
                                     uint4* __restrict__ dst,
                                     InnerRowLayout layout,
                                     std::size_t total_rows,
                                     std::size_t row_u4) {
  for (std::size_t row = static_cast<std::size_t>(blockIdx.x); row < total_rows;
       row += static_cast<std::size_t>(gridDim.x)) {
    std::size_t rem = row;
    int64_t in_base = 0;
    int64_t out_base = 0;
    for (int d = layout.ndim - 1; d >= 0; --d) {
      const std::size_t dim = static_cast<std::size_t>(layout.shape[d]);
      const int64_t coord = static_cast<int64_t>(rem % dim);
      rem /= dim;
      in_base += coord * layout.in_row_strides_u4[d];
      out_base += coord * layout.out_row_strides_u4[d];
    }
    const uint4* s = src + in_base;
    uint4* d_ptr = dst + out_base;
    for (std::size_t j = threadIdx.x; j < row_u4; j += blockDim.x) {
      d_ptr[j] = s[j];
    }
  }
}

}  // namespace

void LaunchCopyContiguousU4(const void* src, void* dst, std::size_t total_bytes,
                            cudaStream_t stream) {
  const std::size_t nvec = total_bytes >> 4;
  if (nvec == 0) return;
  constexpr unsigned kThreads = 256;
  const auto blocks = static_cast<unsigned>(
      std::min<std::size_t>((nvec + kThreads - 1) / kThreads, 65535));
  CopyContiguousU4Kernel<<<blocks, kThreads, 0, stream>>>(
      static_cast<const uint4*>(src), static_cast<uint4*>(dst), nvec);
}

void LaunchCopyInnerRowU4(const void* src, void* dst,
                          const InnerRowLayout& layout, std::size_t total_rows,
                          std::size_t row_bytes, cudaStream_t stream) {
  if (total_rows == 0 || row_bytes == 0) return;
  const std::size_t row_u4 = row_bytes >> 4;
  unsigned threads = 32;
  while (threads < row_u4 && threads < 256) threads <<= 1;
  const unsigned blocks =
      static_cast<unsigned>(std::min<std::size_t>(total_rows, 65535));
  CopyInnerRowU4Kernel<<<blocks, threads, 0, stream>>>(
      static_cast<const uint4*>(src), static_cast<uint4*>(dst), layout,
      total_rows, row_u4);
}

}  // namespace infini::ops::nvidia_copy_detail
