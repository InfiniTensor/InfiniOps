#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <infini/ops/provider_sdk.h>
#include <stdexcept>

namespace hygon_pairs {
inline void check(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
__device__ inline bool normalize(std::int64_t &r,std::int64_t &c,
                                  std::int64_t h,std::int64_t w) {
  if (r < -h || r >= h || c < -w || c >= w) return false;
  if (r < 0) r += h;
  if (c < 0) c += w;
  return true;
}
static __global__ void validate(const std::int64_t *rows,const std::int64_t *cols,
                         std::size_t n,std::int64_t h,std::int64_t w,int *bad) {
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
      i<n;i+=std::size_t(gridDim.x)*blockDim.x) {
    auto r=rows[i],c=cols[i];
    if(!normalize(r,c,h,w)) atomicExch(bad,1);
  }
}
// The public SDK accepts caller-provided storage. Check the status word
// against every bound tensor before issuing even the first async memset.
// All four tensors are required to be contiguous by provider qualification.
inline void validate_all(const infini::ops::Context &ctx,
                         const std::int64_t *rows, const std::int64_t *cols,
                         std::size_t n, std::int64_t h, std::int64_t w,
                         unsigned blocks,
                         std::initializer_list<const infini::ops::Tensor *> tensors) {
  constexpr auto max_address = std::numeric_limits<std::uintptr_t>::max();
  const auto status_address = reinterpret_cast<std::uintptr_t>(ctx.workspace);
  if (!status_address || status_address % alignof(int) ||
      ctx.workspace_size_in_bytes < sizeof(int) ||
      status_address > max_address - sizeof(int))
    throw std::invalid_argument("Hygon index validation requires aligned status storage");
  for (const auto *t : tensors) {
    if (!t->numel()) continue;
    const auto address = reinterpret_cast<std::uintptr_t>(t->data());
    const auto width = t->element_size();
    if (!address || !width || t->numel() > (max_address - address) / width)
      throw std::invalid_argument("Hygon index validation received an invalid tensor span");
    if (status_address < address + t->numel() * width &&
        address < status_address + sizeof(int))
      throw std::invalid_argument("Hygon index validation workspace overlaps a tensor");
  }
  auto stream = static_cast<cudaStream_t>(ctx.stream);
  auto *bad = static_cast<int *>(ctx.workspace);
  check(cudaMemsetAsync(bad, 0, sizeof(*bad), stream));
  validate<<<blocks, 256, 0, stream>>>(rows, cols, n, h, w, bad);
  check(cudaPeekAtLastError());
  check(cudaStreamSynchronize(stream));
  int status = 0;
  check(cudaMemcpy(&status, bad, sizeof(status), cudaMemcpyDeviceToHost));
  if (status)
    throw std::out_of_range("Index pair is out of bounds");
}
} // namespace hygon_pairs
