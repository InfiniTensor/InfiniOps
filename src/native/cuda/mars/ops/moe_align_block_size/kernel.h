#ifndef INFINI_OPS_MARS_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_
#define INFINI_OPS_MARS_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_
#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/moe_align_block_size/kernel.h"
namespace infini::ops {
namespace mars_align {

__device__ __forceinline__ int Scan(int x) {
  for (int d = 1; d < 32; d *= 2) {
    int y = __shfl_up_sync(0xffffffffu, x, d, 32);
    if ((threadIdx.x & 31) >= d) x += y;
  }
  return x;
}

// Build the padded block plan. Short decode batches also fit in this CTA.
template <bool Small>
static __global__ void Plan(const int* ids, int n, int experts, int size,
                            int* sorted, int capacity, int* blocks, int count,
                            int* total) {
  __shared__ int hist[512], offsets[16], routes[512];
  int t = threadIdx.x;
  hist[t] = 0;
  for (int i = t; i < count; i += 512) blocks[i] = -1;
  for (int i = t; i < capacity; i += 512) sorted[i] = n;
  __syncthreads();
  for (int i = t; i < n; i += 512) {
    int e = ids[i];
    if constexpr (Small) routes[t] = e;
    if (unsigned(e) < unsigned(experts)) atomicAdd(hist + e, 1);
  }
  __syncthreads();
  int len = (hist[t] + size - 1) / size;
  int end = Scan(len);
  if ((t & 31) == 31) offsets[t >> 5] = end;
  __syncthreads();
  if (t < 32) {
    int x = Scan(t < 16 ? offsets[t] : 0);
    if (t < 16) offsets[t] = x;
    if (t == 15) *total = x * size;
  }
  __syncthreads();
  if (t >= 32) end += offsets[(t >> 5) - 1];
  for (int i = end - len; i < end; ++i) blocks[i] = t;
  if constexpr (Small) {
    hist[t] = (end - len) * size;
    __syncthreads();
    if (t < n && unsigned(routes[t]) < unsigned(experts)) {
      int rank = 0;
      for (int i = 0; i < t; ++i) rank += routes[i] == routes[t];
      sorted[hist[routes[t]] + rank] = t;
    }
  }
}

// Each CTA owns one expert's contiguous range. Scan in input order to
// preserve deterministic routing without allocating a permutation buffer.
static __global__ void Scatter(const int* ids, int n, int size,
                               const int* blocks, const int* total, int* sorted) {
  int e = blockIdx.x, t = threadIdx.x;
  int lo = 0, hi = *total / size;
  while (lo < hi) {
    int mid = (lo + hi) / 2;
    if (blocks[mid] < e) lo = mid + 1;
    else hi = mid;
  }
  int dst = lo * size;
  if (dst >= *total || blocks[lo] != e) return;
  __shared__ int sums[8];
  for (int i = t; i < n + t; i += 256) {
    bool hit = i < n && ids[i] == e;
    int x = Scan(hit);
    if ((t & 31) == 31) sums[t >> 5] = x;
    __syncthreads();
    int before = 0, matches = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      matches += sums[j];
      if (j < (t >> 5)) before += sums[j];
    }
    if (hit) sorted[dst + before + x - 1] = i;
    dst += matches;
    __syncthreads();
  }
}
}  // namespace mars_align

template <>
class Operator<MoeAlignBlockSize, Device::Type::kMars>
    : public CudaMoeAlignBlockSize<Runtime<Device::Type::kMars>> {
  using Backend = Runtime<Device::Type::kMars>;
  using Base = CudaMoeAlignBlockSize<Backend>;
 public:
  using Base::Base;

 protected:
  void Run(const Tensor ids, const std::optional<Tensor> map,
           const int64_t experts, const int64_t size, Tensor sorted,
           Tensor blocks, Tensor total) const override {
    if (map || experts > 512 || experts < 1 || numel_ > (1u << 26) ||
        sorted_token_ids_size_ > (1u << 29) || experts_ids_size_ > (1u << 29) ||
        size > (1 << 26)) {
      return Base::Run(ids, map, experts, size, sorted, blocks, total);
    }
    moe_align_block_size_detail::DeviceGuard<Backend> guard{
        static_cast<int>(topk_ids_metadata_.device().index())};
    auto stream = static_cast<Backend::Stream>(stream_);
    auto in = reinterpret_cast<const int*>(ids.data());
    auto out = reinterpret_cast<int*>(sorted.data());
    auto plan = reinterpret_cast<int*>(blocks.data());
    auto pad = reinterpret_cast<int*>(total.data());
    if (numel_ <= 512) {
      mars_align::Plan<true><<<1, 512, 0, stream>>>(
          in, numel_, experts, size, out, sorted_token_ids_size_, plan,
          experts_ids_size_, pad);
    } else {
      mars_align::Plan<false><<<1, 512, 0, stream>>>(
          in, numel_, experts, size, out, sorted_token_ids_size_, plan,
          experts_ids_size_, pad);
      mars_align::Scatter<<<experts, 256, 0, stream>>>(
          in, numel_, size, plan, pad, out);
    }
  }
};
}  // namespace infini::ops
#endif
