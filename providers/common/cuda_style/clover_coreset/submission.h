// Adapted from InfiniTensor/InfiniOps 4d32ac426fa190d467584be3139753c43ff393dd.
#pragma once
#include <infini/ops/contracts/clover_coreset.h>

#include "common/generic_utils.h"
#include "dispatcher.h"
#include "kernel.cuh"

#include <algorithm>
#include <climits>
#include <cstdint>

namespace infini::ops::cuda_style {

namespace coreset_launch_detail {

// A lane's row of eight elements goes through 16-byte accesses when the
// element is 16 or 32 bits wide and both tensors start on a 16-byte boundary.
inline bool VectorRows(const Tensor& logits, const Tensor& out) {
  const auto element = logits.element_size();
  return (element == 2 || element == 4) &&
         reinterpret_cast<std::uintptr_t>(logits.data()) % 16 == 0 &&
         reinterpret_cast<std::uintptr_t>(out.data()) % 16 == 0;
}

}  // namespace coreset_launch_detail


template <typename Backend>
struct CloverCoresetSubmission {
  using Contract = contracts::CloverCoreset;
  explicit CloverCoresetSubmission(const Context &) {}

  static Support supports(const Contract::Args &a, const Contract::Attrs &t) {
    if (t.block_size > clover_coreset_detail::kMaxRows || t.top_k != clover_coreset_detail::kTop ||
        a.logits.size(1) != kCloverCoresetExperts || a.logits.size(0) / t.block_size > INT_MAX)
      return Support::No("CloverCoreset: unsupported kernel geometry");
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
    // One thread block per routing block (no workspace: the masses and the
    // allow list stay in its shared memory): a warp per row, at least the
    // eight warps of the sort. The shared memory size stays below the 48 KB
    // every device gives a block without opting in.
    const int rows = static_cast<int>(block_size);
    const int threads = (std::max)(rows, clover_coreset_detail::kSortWarps) *
                        clover_coreset_detail::kWarp;
    const int vector = coreset_launch_detail::VectorRows(logits, out) ? 1 : 0;

    DispatchFunc<ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>>(
        {static_cast<int64_t>(logits.dtype())},
        [&](auto list_tag) {
          using Data = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          CloverCoresetKernel<Backend::kDeviceType, Data>
              <<<static_cast<unsigned>(blocks), threads,
                 clover_coreset_detail::kSmemBytes, cuda_stream>>>(
                  reinterpret_cast<const Data*>(logits.data()),
                  reinterpret_cast<Data*>(const_cast<void *>(out.data())), rows,
                  static_cast<float>(top_p), vector);
        },
        "CudaCloverCoreset::operator()");
  }
};
} // namespace infini::ops::cuda_style
