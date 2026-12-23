// Adapted from InfiniTensor/InfiniOps 4d32ac426fa190d467584be3139753c43ff393dd.
#pragma once
#include <infini/ops/contracts/clover_live_mask.h>

#include "common/generic_utils.h"
#include "dispatcher.h"
#include "kernel.cuh"

#include <algorithm>
#include <climits>
#include <cstdint>

namespace infini::ops::cuda_style {


template <typename Backend>
struct CloverLiveMaskSubmission {
  using Contract = contracts::CloverLiveMask;
  explicit CloverLiveMaskSubmission(const Context &) {}

  static Support supports(const Contract::Args &a, const Contract::Attrs &) {
    if (a.ids.numel() > std::uint64_t(INT_MAX) * 128)
      return Support::No("CloverLiveMask: unsupported kernel geometry");
    return Support::Yes();
  }

  void run(typename Backend::Stream cuda_stream, const Contract::Args &a,
           const Contract::Attrs &t) const {
    const auto &ids = a.ids;
    const auto &previous = a.previous;
    const auto &live = a.live;
    const auto mask_id = t.mask_id;
    const auto refresh = t.refresh;
    const auto n = ids.numel();
    if (n == 0) return;
    constexpr unsigned int kThreads = 128;
    const auto blocks = utils::CeilDiv(n, std::size_t{kThreads});

    DispatchFunc<List<DataType::kInt32, DataType::kInt64>>(
        {static_cast<int64_t>(ids.dtype())},
        [&](auto list_tag) {
          using Index = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          CloverLiveMaskKernel<Backend::kDeviceType, Index>
              <<<static_cast<unsigned>(blocks), kThreads, 0, cuda_stream>>>(
                  reinterpret_cast<const Index*>(ids.data()),
                  reinterpret_cast<Index*>(const_cast<void *>(previous.data())),
                  static_cast<int64_t>(mask_id), refresh ? 1 : 0,
                  reinterpret_cast<int8_t*>(const_cast<void *>(live.data())), n);
        },
        "CudaCloverLiveMask::operator()");
  }
};
} // namespace infini::ops::cuda_style
