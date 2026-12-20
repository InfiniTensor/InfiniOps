#ifndef INFINI_OPS_MOORE_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_
#define INFINI_OPS_MOORE_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_

#include <musa_runtime.h>

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>

#include "base/moe_align_block_size.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/moe_align_block_size/kernel.cuh"

namespace infini::ops {
namespace moore_moe_align_detail {
// Stable expert-local ranks for at most 256 routes. The prefix and the
// scatter stay in one CTA so no device-to-host count transfer is needed.
__global__ void AlignDecode(const int* ids, int routes, int n_experts,
                            int* sorted, int* experts, int* total, int rows,
                            int blocks) {
  const int t = threadIdx.x;
  __shared__ int bucket[256], values[256];
  bucket[t] = 0;
  values[t] = t < routes ? ids[t] : -1;
  for (int i = t; i < rows; i += 256) sorted[i] = routes;
  for (int i = t; i < blocks; i += 256) experts[i] = -1;
  __syncthreads();
  const int id = values[t];
  const bool valid = id >= 0 && id < n_experts;
  if (valid) atomicAdd(bucket + id, 1);
  __syncthreads();
  const int padded = (bucket[t] + 15) & ~15;
  using Scan = cub::BlockScan<int, 256>;
  __shared__ typename Scan::TempStorage storage;
  int start;
  Scan(storage).ExclusiveSum(padded, start);
  bucket[t] = start;
  if (t == 255) *total = start + padded;
  for (int i = start; i < start + padded; i += 16) experts[i / 16] = t;
  __syncthreads();
  if (valid) {
    int pos = bucket[id];
#pragma unroll 8
    for (int i = 0; i < t; ++i) pos += values[i] == id;
    sorted[pos] = t;
  }
}

// A bit per route gives a stable within-expert rank without
// scanning up to 128 preceding IDs in each lane.
__global__ void Bitset(const int* ids, int routes, int n_experts, int* sorted,
                       int* experts, int* total, int rows, int blocks) {
  const int t = threadIdx.x;
  __shared__ int bucket[256];
  __shared__ unsigned lanes[4][256];
  for (int j = 0; j < 4; ++j) lanes[j][t] = 0;
  const int id = t < routes ? ids[t] : -1;
  for (int i = t; i < rows; i += 256) sorted[i] = routes;
  for (int i = t; i < blocks; i += 256) experts[i] = -1;
  __syncthreads();

  const bool valid = id >= 0 && id < n_experts;
  if (valid) atomicOr(&lanes[t / 32][id], 1u << (t % 32));
  __syncthreads();
  int n = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) n += __popc(lanes[j][t]);
  const int padded = (n + 15) & ~15;
  using Scan = cub::BlockScan<int, 256>;
  __shared__ typename Scan::TempStorage storage;
  int start;
  Scan(storage).ExclusiveSum(padded, start);
  bucket[t] = start;
  if (t == 255) *total = start + padded;
  for (int i = start; i < start + padded; i += 16) experts[i / 16] = t;
  __syncthreads();
  if (valid) {
    int pos = bucket[id];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      unsigned m = j < t / 32 ? ~0u : j == t / 32 ? (1u << (t % 32)) - 1 : 0;
      pos += __popc(lanes[j][id] & m);
    }
    sorted[pos] = t;
  }
}

// Count/prefix/scatter follows vllm-musa's moe_align_sum_kernels.cu.
// Block prefix scatter retains the existing ascending route order per expert.
__global__ void Count(const int32_t* ids, size_t routes, int32_t* counts,
                      int32_t* sorted, size_t rows, int32_t* experts,
                      size_t blocks, int n_experts) {
  const int expert = blockIdx.x;
  const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  for (size_t i = tid; i < rows; i += gridDim.x * blockDim.x)
    sorted[i] = routes;
  for (size_t i = tid; i < blocks; i += gridDim.x * blockDim.x) experts[i] = -1;
  if (expert >= n_experts) {
    if (!threadIdx.x) counts[expert] = 0;
    return;
  }
  int count = 0;
  if (reinterpret_cast<uintptr_t>(ids) % 16 == 0 && routes % 4 == 0) {
    for (size_t i = threadIdx.x; i < routes / 4; i += blockDim.x) {
      const int4 v = reinterpret_cast<const int4*>(ids)[i];
      count +=
          (v.x == expert) + (v.y == expert) + (v.z == expert) + (v.w == expert);
    }
  } else {
    for (size_t i = threadIdx.x; i < routes; i += blockDim.x)
      count += ids[i] == expert;
  }
  using Reduce = cub::BlockReduce<int, 256>;
  __shared__ typename Reduce::TempStorage storage;
  const int sum = Reduce(storage).Sum(count);
  if (!threadIdx.x) counts[expert] = sum;
}

__global__ void Prefix(const int32_t* counts, int block_size, int32_t* offsets,
                       int32_t* experts, int32_t* total) {
  const int expert = threadIdx.x;
  const int padded =
      (counts[expert] + block_size - 1) / block_size * block_size;
  using Scan = cub::BlockScan<int, 256>;
  __shared__ typename Scan::TempStorage storage;
  int begin;
  Scan(storage).ExclusiveSum(padded, begin);
  offsets[expert] = begin;
  if (expert == 255) *total = begin + padded;
  for (int i = begin; i < begin + padded; i += block_size)
    experts[i / block_size] = expert;
}

__global__ void Scatter(const int32_t* ids, size_t routes,
                        const int32_t* counts, const int32_t* offsets,
                        int32_t* sorted) {
  const int expert = blockIdx.x;
  if (!counts[expert]) return;
  using Scan = cub::BlockScan<int, 256>;
  __shared__ typename Scan::TempStorage scan;
  int offset = offsets[expert];
  for (size_t begin = 0; begin < routes; begin += blockDim.x * 4) {
    const size_t i = begin + threadIdx.x * 4;
    unsigned mask = 0;
    if (i + 4 <= routes && reinterpret_cast<uintptr_t>(ids) % 16 == 0) {
      const int4 v = *reinterpret_cast<const int4*>(ids + i);
      mask = (v.x == expert) | ((v.y == expert) << 1) | ((v.z == expert) << 2) |
             ((v.w == expert) << 3);
    } else {
      for (int j = 0; j < 4 && i + j < routes; ++j)
        mask |= (ids[i + j] == expert) << j;
    }
    int previous, total;
    Scan(scan).ExclusiveSum(__popc(mask), previous, total);
    __syncthreads();
    while (mask) {
      sorted[offset + previous++] = i + __ffs(mask) - 1;
      mask &= mask - 1;
    }
    offset += total;
  }
}
}  // namespace moore_moe_align_detail

template <>
class Operator<MoeAlignBlockSize, Device::Type::kMoore>
    : public MoeAlignBlockSize {
 public:
  using MoeAlignBlockSize::MoeAlignBlockSize;
  bool capture_safe() const override { return workspace_size_in_bytes() == 0; }
  using MoeAlignBlockSize::operator();
  size_t workspace_size_in_bytes() const override {
    return (num_experts_ == 256 || num_experts_ == 129 ||
            num_experts_ == 128) &&
                   !expert_map_metadata_ && numel_ >= 512
               ? 512 * sizeof(int32_t)
               : 0;
  }

 protected:
  void Run(const Tensor topk_ids, const std::optional<Tensor> expert_map,
           const int64_t num_experts, const int64_t block_size,
           Tensor sorted_token_ids, Tensor experts_ids,
           Tensor num_tokens_post_pad) const override {
    if (!expert_map && num_experts <= 256 && numel_ <= 256 &&
        block_size == 16) {
      if (numel_ == 128) {
        moore_moe_align_detail::
            Bitset<<<1, 256, 0, static_cast<musaStream_t>(stream_)>>>(
                static_cast<const int*>(topk_ids.data()), numel_, num_experts,
                static_cast<int*>(sorted_token_ids.data()),
                static_cast<int*>(experts_ids.data()),
                static_cast<int*>(num_tokens_post_pad.data()),
                sorted_token_ids_size_, experts_ids_size_);
      } else {
        moore_moe_align_detail::
            AlignDecode<<<1, 256, 0, static_cast<musaStream_t>(stream_)>>>(
                static_cast<const int*>(topk_ids.data()), numel_, num_experts,
                static_cast<int*>(sorted_token_ids.data()),
                static_cast<int*>(experts_ids.data()),
                static_cast<int*>(num_tokens_post_pad.data()),
                sorted_token_ids_size_, experts_ids_size_);
      }
    } else if (workspace_size_in_bytes()) {
      const auto stream = static_cast<musaStream_t>(stream_);
      if (!workspace_ && !scratch_)
        scratch_ = buffer_.Allocate(workspace_size_in_bytes());
      auto counts = static_cast<int32_t*>(workspace_ ? workspace_ : scratch_);
      auto offsets = counts + 256;
      auto sorted = static_cast<int32_t*>(sorted_token_ids.data());
      auto experts = static_cast<int32_t*>(experts_ids.data());
      const auto ids = static_cast<const int32_t*>(topk_ids.data());
      moore_moe_align_detail::Count<<<256, 256, 0, stream>>>(
          ids, numel_, counts, sorted, sorted_token_ids_size_, experts,
          experts_ids_size_, num_experts);
      moore_moe_align_detail::Prefix<<<1, 256, 0, stream>>>(
          counts, block_size, offsets, experts,
          static_cast<int32_t*>(num_tokens_post_pad.data()));
      moore_moe_align_detail::Scatter<<<256, 256, 0, stream>>>(
          ids, numel_, counts, offsets, sorted);
    } else {
      moe_align_block_size_detail::MoeAlignBlockSizeKernel<Device::Type::kMoore>
          <<<1, 256, num_experts * sizeof(int32_t),
             static_cast<musaStream_t>(stream_)>>>(
              static_cast<const int32_t*>(topk_ids.data()),
              expert_map ? static_cast<const int32_t*>(expert_map->data())
                         : nullptr,
              static_cast<int32_t*>(sorted_token_ids.data()),
              static_cast<int32_t*>(experts_ids.data()),
              static_cast<int32_t*>(num_tokens_post_pad.data()), numel_,
              num_experts, block_size, sorted_token_ids_size_,
              experts_ids_size_, expert_map ? expert_map->numel() : 0);
    }
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess && "Moore MoeAlignBlockSize launch failed.");
  }

 private:
  mutable CudaDeviceBuffer<Runtime<Device::Type::kMoore>> buffer_;
  mutable void* scratch_{nullptr};
};
}  // namespace infini::ops
#endif
