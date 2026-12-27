#include <cuda_runtime_api.h>

#include <cassert>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <cub/block/block_scan.cuh>

#include "native/cuda/hygon/ops/moe_align_block_size/kernel.cuh"
#include "native/cuda/hygon/ops/moe_align_block_size/kernel.h"

namespace infini::ops {
namespace {

// Every expert occupies at most one padded block in this range.
__global__ void AlignSmallBatch(const int32_t *topk, const int32_t *map,
                                int32_t *sorted, int32_t *experts, int32_t *total,
                                int count, int num_experts, int block_size,
                                size_t sorted_size, size_t expert_size, int map_size) {
  using moe_align_block_size_hygon_detail::MapExpertId;
  __shared__ int selected[16];
  __shared__ bool first[16];
  const int lane = threadIdx.x;
  for (size_t i = lane; i < sorted_size; i += blockDim.x) sorted[i] = count;
  for (size_t i = lane; i < expert_size; i += blockDim.x) experts[i] = -1;
  const int expert = lane < count ? MapExpertId(topk[lane], map, num_experts, map_size) : -1;
  if (lane < count) selected[lane] = expert;
  __syncthreads();

  int within_expert = 0;
  if (expert >= 0) {
    for (int i = 0; i < lane; ++i) within_expert += selected[i] == expert;
  }
  if (lane < count) first[lane] = expert >= 0 && within_expert == 0;
  __syncthreads();

  if (expert >= 0) {
    int preceding_experts = 0;
    for (int i = 0; i < count; ++i) preceding_experts += first[i] && selected[i] < expert;
    sorted[preceding_experts * block_size + within_expert] = lane;
    if (within_expert == 0) experts[preceding_experts] = expert;
  }
  if (lane == 0) {
    int groups = 0;
    for (int i = 0; i < count; ++i) groups += first[i];
    *total = groups * block_size;
  }
}

// Compute the padded offsets for all experts before scattering. Each
// scatter wave owns one expert so ballot ranks preserve the input ordering.
__global__ void CountAndScanExperts(const int32_t *topk, const int32_t *map,
                                      int32_t *sorted, int32_t *experts,
                                      int32_t *total, int32_t *offsets, int count,
                                      int num_experts, int block_size,
                                      size_t sorted_size, size_t expert_size, int map_size) {
  using moe_align_block_size_hygon_detail::MapExpertId;
  constexpr int kThreads = 256;
  using Scan = cub::BlockScan<int32_t, kThreads>;
  __shared__ int32_t counts[kThreads];
  __shared__ typename Scan::TempStorage scan_buffer;
  const int lane = threadIdx.x;
  for (size_t i = lane; i < sorted_size; i += kThreads) sorted[i] = count;
  for (size_t i = lane; i < expert_size; i += kThreads) experts[i] = -1;
  counts[lane] = 0;
  __syncthreads();
  for (int i = lane; i < count; i += kThreads) {
    const int expert = MapExpertId(topk[i], map, num_experts, map_size);
    if (expert >= 0) atomicAdd(&counts[expert], 1);
  }
  __syncthreads();
  const int padded = (counts[lane] + block_size - 1) / block_size * block_size;
  int offset, size;
  Scan(scan_buffer).ExclusiveSum(padded, offset, size);
  // Separate expert sentinel initialization from writes to active blocks.
  __syncthreads();
  if (lane < num_experts) offsets[lane] = offset;
  if (lane == 0) {
    *total = size;
    offsets[num_experts] = size;
  }
  for (int i = 0; i < padded; i += block_size) {
    experts[(offset+i)/block_size] = lane;
  }
  // Decode rows fit in two waves. Use ballot ranks to preserve input
// order and reuse the unused upper half of the scan counters.
  if (count<=128 && num_experts==128 && block_size==16) {
    const int e=lane<count ? MapExpertId(topk[lane],map,num_experts,map_size) : -1;
    int rank=0;
    if(lane<128) {
      unsigned long long match=__ballot_sync(0xffffffffffffffffull,e>=0);
#pragma unroll
      for(int bit=0;bit<7;++bit) {
          const bool flag=(e>>bit)&1;
          unsigned long long mask=__ballot_sync(0xffffffffffffffffull,flag);
          match &= flag?mask:~mask;
      }
      rank=__popcll(match & ((1ull<<(lane%64))-1));
      if(lane<64 && e>=0 && !rank) counts[128+e]=__popcll(match);
    }
    __syncthreads();
    if(e>=0) sorted[offsets[e]+rank+(lane>=64 ? counts[128+e]:0)]=lane;
  }

}

__global__ void ScatterExpertPairs(const int32_t *topk, const int32_t *map,
                                     const int32_t *offsets, int32_t *sorted,
                                     int count, int num_experts, int map_size) {
  using moe_align_block_size_hygon_detail::MapExpertId;
  constexpr int kWave = 64;
  const int expert = blockIdx.x;
  int offset = offsets[expert];
  if (offset == offsets[expert + 1]) return;
  const int lane = threadIdx.x;
  for (int start = 0; start < count; start += kWave) {
    const int pair = start + lane;
    const bool match = pair < count && MapExpertId(topk[pair], map, num_experts, map_size) == expert;
    const unsigned long long mask = __ballot_sync(0xffffffffffffffffull, match);
    if (match) {
      const int rank = __popcll(mask & ((1ull << lane) - 1));
      sorted[offset + rank] = pair;
    }
    offset += __popcll(mask);
  }
}

class DeviceGuard {
 public:
  explicit DeviceGuard(int device_index) {
    auto status = cudaGetDevice(&previous_device_);
    assert(status == cudaSuccess &&
           "`MoeAlignBlockSize` failed to query the current CUDA device");

    if (previous_device_ != device_index) {
      status = cudaSetDevice(device_index);
      assert(status == cudaSuccess &&
             "`MoeAlignBlockSize` failed to select the input CUDA device");
      restore_ = true;
    }
  }

  ~DeviceGuard() {
    if (restore_) {
      const auto status = cudaSetDevice(previous_device_);
      assert(status == cudaSuccess &&
             "`MoeAlignBlockSize` failed to restore the CUDA device");
    }
  }

 private:
  int previous_device_{0};

  bool restore_{false};
};

}  // namespace

Operator<MoeAlignBlockSize, Device::Type::kHygon, 0>::Operator(
    const Tensor topk_ids, const std::optional<Tensor> expert_map,
    const int64_t num_experts, const int64_t block_size,
    Tensor sorted_token_ids, Tensor experts_ids, Tensor num_tokens_post_pad)
    : MoeAlignBlockSize{topk_ids,           expert_map,      num_experts,
                        block_size,         sorted_token_ids, experts_ids,
                        num_tokens_post_pad},
      device_index_{topk_ids.device().index()} {}

void Operator<MoeAlignBlockSize, Device::Type::kHygon, 0>::Run(
    const Tensor topk_ids, const std::optional<Tensor> maybe_expert_map,
    const int64_t num_experts, const int64_t block_size,
    Tensor sorted_token_ids, Tensor experts_ids,
    Tensor num_tokens_post_pad) const {
  DeviceGuard device_guard{device_index_};

  if (numel_ <= 16 && numel_ <= block_size_) {
    AlignSmallBatch<<<1, 64, 0, static_cast<cudaStream_t>(stream_)>>>(
        static_cast<const int32_t *>(topk_ids.data()),
        maybe_expert_map ? static_cast<const int32_t *>(maybe_expert_map->data()) : nullptr,
        static_cast<int32_t *>(sorted_token_ids.data()),
        static_cast<int32_t *>(experts_ids.data()),
        static_cast<int32_t *>(num_tokens_post_pad.data()), numel_, num_experts_, block_size_,
        sorted_token_ids_size_, experts_ids_size_, maybe_expert_map ? maybe_expert_map->numel() : 0);
    return;
  }

  const size_t workspace_size = workspace_size_in_bytes();
  if (workspace_size != 0) {
    if (!workspace_ || workspace_size_in_bytes_ < workspace_size) {
      throw std::invalid_argument("Hygon MoE alignment requires an expert-offset workspace");
    }
    auto *offsets = static_cast<int32_t *>(workspace_);
    auto stream = static_cast<cudaStream_t>(stream_);
    auto *ids = static_cast<const int32_t *>(topk_ids.data());
    auto *map = maybe_expert_map ? static_cast<const int32_t *>(maybe_expert_map->data()) : nullptr;
    auto *sorted = static_cast<int32_t *>(sorted_token_ids.data());
    const int map_size = maybe_expert_map ? maybe_expert_map->numel() : 0;
    CountAndScanExperts<<<1, 256, 0, stream>>>(
        ids, map, sorted, static_cast<int32_t *>(experts_ids.data()),
        static_cast<int32_t *>(num_tokens_post_pad.data()), offsets, numel_, num_experts_,
        block_size_, sorted_token_ids_size_, experts_ids_size_, map_size);
    if (numel_<=128 && num_experts_==128 && block_size_==16) return;
    ScatterExpertPairs<<<num_experts_, 64, 0, stream>>>(
        ids, map, offsets, sorted, numel_, num_experts_, map_size);
    return;
  }

  constexpr int32_t kThreads = 256;
  const auto shared_memory_size =
      static_cast<size_t>(num_experts_) * sizeof(int32_t);
  moe_align_block_size_hygon_detail::MoeAlignBlockSizeKernel<<<
      1, kThreads, shared_memory_size, static_cast<cudaStream_t>(stream_)>>>(
      reinterpret_cast<const int32_t*>(topk_ids.data()),
      maybe_expert_map
          ? reinterpret_cast<const int32_t*>(maybe_expert_map->data())
          : nullptr,
      reinterpret_cast<int32_t*>(sorted_token_ids.data()),
      reinterpret_cast<int32_t*>(experts_ids.data()),
      reinterpret_cast<int32_t*>(num_tokens_post_pad.data()), numel_,
      static_cast<int32_t>(num_experts_), static_cast<int32_t>(block_size_),
      sorted_token_ids_size_, experts_ids_size_,
      maybe_expert_map ? static_cast<int32_t>(maybe_expert_map->numel()) : 0);

  const auto status = cudaGetLastError();
  assert(status == cudaSuccess &&
         "`MoeAlignBlockSize` CUDA kernel launch failed");
}

}  // namespace infini::ops
