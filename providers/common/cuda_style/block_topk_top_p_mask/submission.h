// Adapted from InfiniTensor/InfiniOps 4d32ac426fa190d467584be3139753c43ff393dd.
#pragma once
#include <infini/ops/contracts/block_topk_top_p_mask.h>

#include "common/generic_utils.h"
#include "dispatcher.h"
#include "kernel.cuh"
#include "../../gpu/block_topk_top_p_mask_kernel.cuh"

#include <algorithm>
#include <climits>
#include <cstdint>

namespace infini::ops::cuda_style {

namespace block_topk_launch_detail {

// A lane's row of eight elements goes through 16-byte accesses when the
// element is 16 or 32 bits wide and both tensors start on a 16-byte boundary.
inline bool VectorRows(const Tensor& logits, const Tensor& out) {
  const auto element = logits.element_size();
  return (element == 2 || element == 4) &&
         reinterpret_cast<std::uintptr_t>(logits.data()) % 16 == 0 &&
         reinterpret_cast<std::uintptr_t>(out.data()) % 16 == 0;
}

}  // namespace block_topk_launch_detail


template <typename Backend>
struct BlockTopkTopPMaskSubmission {
  using Contract = contracts::BlockTopkTopPMask;
  explicit BlockTopkTopPMaskSubmission(const Context &) {}

  static Support supports(const Contract::Args &a, const Contract::Attrs &t) {
    if (a.logits.size(1) > block_topk_top_p_mask_gpu::capacity ||
        a.logits.size(0) / t.block_size > INT_MAX)
      return Support::No("BlockTopkTopPMask: unsupported kernel geometry");
    return Support::Yes();
  }

  void run(typename Backend::Stream cuda_stream, const Contract::Args &a,
           const Contract::Attrs &t) const {
    const auto &logits = a.logits;
    const auto &out = a.out;
    const auto block_size = t.block_size;
    const auto top_p = t.top_p;
    const auto blocks = logits.size(0) / block_size;
    if (blocks == 0) return;
    if (logits.size(1) != kBlockTopkWidth || t.top_k != block_topk_top_p_mask_detail::kTop ||
        block_size > block_topk_top_p_mask_detail::kMaxRows) {
      DispatchFunc<ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>>(
          {static_cast<int64_t>(logits.dtype())},
          [&](auto list_tag) {
            using Data = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
            using Dense = block_math::Dense<Backend::kDeviceType, Data>;
            block_topk_top_p_mask_gpu::block_mask<<<static_cast<unsigned>(blocks),
                block_topk_top_p_mask_gpu::capacity, 0, cuda_stream>>>(
                    Dense(logits), Dense(out), block_size, t.top_k, static_cast<float>(top_p));
          },
          "BlockTopkTopPMask");
      return;
    }
    // One thread block per routing block (no workspace: the masses and the
    // allow list stay in its shared memory): a warp per row, at least the
    // eight warps of the sort. The shared memory size stays below the 48 KB
    // every device gives a block without opting in.
    const int rows = static_cast<int>(block_size);
    const int threads = (std::max)(rows, block_topk_top_p_mask_detail::kSortWarps) *
                        block_topk_top_p_mask_detail::kWarp;
    const int vector = block_topk_launch_detail::VectorRows(logits, out) ? 1 : 0;

    DispatchFunc<ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>>(
        {static_cast<int64_t>(logits.dtype())},
        [&](auto list_tag) {
          using Data = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          BlockTopkTopPMaskKernel<Backend::kDeviceType, Data>
              <<<static_cast<unsigned>(blocks), threads,
                 block_topk_top_p_mask_detail::kSmemBytes, cuda_stream>>>(
                  reinterpret_cast<const Data*>(logits.data()),
                  reinterpret_cast<Data*>(const_cast<void *>(out.data())), rows,
                  static_cast<float>(top_p), vector);
        },
        "CudaBlockTopkTopPMask::operator()");
  }
};
} // namespace infini::ops::cuda_style
