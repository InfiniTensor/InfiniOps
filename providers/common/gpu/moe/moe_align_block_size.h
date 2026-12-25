#pragma once
#include "../sequence/device.h"
#include <infini/ops/contracts/moe_align_block_size.h>

namespace {
// Each lane owns one expert per pass, preserving the original pair order.
// An inclusive scan gives all lanes their disjoint padded output ranges.
__device__ int32_t mapped(View ids, View map, Size i) {
  int32_t id = ids.at<int32_t>(i);
  return map.ptr ? (Size(id) < map.count ? map.at<int32_t>(id) : -1) : id;
}
__global__ void align_routes(View ids, View map, View sorted, View owners, View total,
                             Size experts, Size block) {
  __shared__ Size prefix[256];
  const Size tid = threadIdx.x;
  for (Size i = tid; i < sorted.count; i += blockDim.x) sorted.at<int32_t>(i) = int32_t(ids.count);
  for (Size i = tid; i < owners.count; i += blockDim.x) owners.at<int32_t>(i) = -1;
  Size base = 0;
  for (Size tile = 0; tile < experts; tile += blockDim.x) {
    Size count = 0, e = tile + tid;
    if (e < experts)
      for (Size i = 0; i < ids.count; ++i) count += Size(mapped(ids, map, i)) == e;
    Size padded = (count + block - 1) / block * block;
    prefix[tid] = padded;
    __syncthreads();
    for (Size stride = 1; stride < blockDim.x; stride <<= 1) {
      const Size delta = tid >= stride ? prefix[tid - stride] : 0;
      __syncthreads();
      prefix[tid] += delta;
      __syncthreads();
    }
    Size pos = base + prefix[tid] - padded;
    base += prefix[blockDim.x - 1];
    __syncthreads();
    if (count) {
      for (Size i = 0; i < padded; i += block) owners.at<int32_t>((pos + i) / block) = int32_t(e);
      for (Size i = 0; i < ids.count; ++i)
        if (Size(mapped(ids, map, i)) == e) sorted.at<int32_t>(pos++) = int32_t(i);
    }
  }
  if (tid == 0) total.at<int32_t>(0) = int32_t(base);
}
struct Native final : RoutedKernel<contracts::MoeAlignBlockSize> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (a.sorted_token_ids.numel() > INT32_MAX || v.num_experts > INT32_MAX || v.block_size > INT32_MAX)
      return Support::No("alignment requires I32 route and expert offsets");
    return RoutedKernel::supports(ctx, a, v);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    align_routes<<<1, 256, 0, static_cast<Stream>(ctx.stream)>>>(
        View(a.topk_ids), View(a.expert_map), View(a.sorted_token_ids), View(a.experts_ids),
        View(a.num_tokens_post_pad), v.num_experts, v.block_size);
    check_launch();
  }
};
} // namespace
