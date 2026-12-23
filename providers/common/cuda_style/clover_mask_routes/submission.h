// Adapted from InfiniTensor/InfiniOps 4d32ac426fa190d467584be3139753c43ff393dd.
#pragma once
#include <infini/ops/contracts/clover_mask_routes.h>

#include "common/generic_utils.h"
#include "dispatcher.h"
#include "kernel.cuh"

#include <algorithm>
#include <climits>
#include <cstdint>

namespace infini::ops::cuda_style {


inline int count_shift(std::size_t width) {
  int count = 0;
  for (; width > 1; width >>= 1) ++count;
  return count;
}

template <typename Backend>
struct CloverMaskRoutesSubmission {
  using Contract = contracts::CloverMaskRoutes;
  explicit CloverMaskRoutesSubmission(const Context &) {}

  static Support supports(const Contract::Args &a, const Contract::Attrs &) {
    if (a.ids.numel() > std::uint64_t(INT_MAX) * 256)
      return Support::No("CloverMaskRoutes: unsupported kernel geometry");
    return Support::Yes();
  }

  void run(typename Backend::Stream cuda_stream, const Contract::Args &a,
           const Contract::Attrs &t) const {
    const auto &ids = a.ids;
    const auto &live = a.live;
    const auto &out = a.out;
    const auto num_experts = t.num_experts;
    const auto n = ids.numel();
    if (n == 0) return;
    const auto width = ids.size(1);
    constexpr unsigned int kThreads = 256;
    const auto blocks = utils::CeilDiv(n, std::size_t{kThreads});
    // A row's width that is a power of two turns the row index into a
    // shift; any other width keeps the division.
    const int shift = width && (width & (width - 1)) == 0 ? count_shift(width) : -1;

    DispatchFunc<List<DataType::kInt32, DataType::kInt64>>(
        {static_cast<int64_t>(ids.dtype())},
        [&](auto list_tag) {
          using Index = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          const Index* id_data = reinterpret_cast<const Index*>(ids.data());
          const int8_t* live_data =
              reinterpret_cast<const int8_t*>(live.data());
          Index* out_data = reinterpret_cast<Index*>(const_cast<void *>(out.data()));
          const Index mask = static_cast<Index>(num_experts);
          if (shift >= 0) {
            CloverMaskRoutesKernel<Backend::kDeviceType, Index>
                <<<static_cast<unsigned>(blocks), kThreads, 0, cuda_stream>>>(
                    id_data, live_data, mask, shift, out_data, n);
          } else {
            CloverMaskRoutesByDivisionKernel<Backend::kDeviceType, Index>
                <<<static_cast<unsigned>(blocks), kThreads, 0, cuda_stream>>>(
                    id_data, live_data, mask, static_cast<int64_t>(width),
                    out_data, n);
          }
        },
        "CudaCloverMaskRoutes::operator()");
  }
};
} // namespace infini::ops::cuda_style
