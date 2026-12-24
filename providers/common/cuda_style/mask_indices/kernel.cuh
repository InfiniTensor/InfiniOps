#pragma once

#include <cub/block/block_scan.cuh>
#include <infini/ops/contracts/equal_int64_scalar.h>
#include <infini/ops/contracts/bool_row_indices.h>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>

namespace infini::ops::cuda_style::mask_indices {
using Equal = contracts::EqualInt64Scalar;
using Indices = contracts::BoolRowIndices;

__global__ void equal_int64_scalar(const std::int64_t *input, std::int64_t threshold,
                                   bool *out, std::size_t n) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += std::size_t(gridDim.x) * blockDim.x)
    out[i] = input[i] == threshold;
}

// A single block scans tiles in order. Count and permutation stay on device.
__global__ void bool_row_indices(const bool *input, bool scatter,
                                 std::int64_t *out, std::size_t n) {
  using Scan = cub::BlockScan<int, 256>;
  __shared__ typename Scan::TempStorage scan_storage;
  std::int64_t count = 0;
  for (std::size_t start = 0; start < n; start += blockDim.x) {
    const std::size_t i = start + threadIdx.x;
    const bool hit = i < n && input[i];
    int rank, total;
    Scan(scan_storage).ExclusiveSum(int(hit), rank, total);
    if (scatter && i < n)
      out[1 + i] = hit ? n + count + rank : i;
    if (!scatter && hit)
      out[1 + count + rank] = i;
    count += total;
    __syncthreads();
  }
  if (!scatter)
    for (std::size_t i = count + threadIdx.x; i < n; i += blockDim.x)
      out[i + 1] = 0;
  if (threadIdx.x == 0) out[0] = count;
}

template<class Backend, class Contract>
class Plan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &ctx, const typename Contract::Args &a,
               const typename Contract::Attrs &attrs) override {
    const auto stream = static_cast<typename Backend::Stream>(ctx.stream);
    const auto n = a.input.numel();
    if constexpr (std::is_same_v<Contract, Equal>) {
      if (!n) return;
      const auto blocks = unsigned(std::min<std::size_t>(1 + (n - 1) / 256, 65535));
      equal_int64_scalar<<<blocks, 256, 0, stream>>>(
          static_cast<const std::int64_t *>(a.input.data()), attrs.threshold,
          static_cast<bool *>(const_cast<void *>(a.out.data())), n);
    } else {
      // Even when n == 0 the output contains a count.
      bool_row_indices<<<1, 256, 0, stream>>>(
          static_cast<const bool *>(a.input.data()), attrs.scatter,
          static_cast<std::int64_t *>(const_cast<void *>(a.out.data())), n);
    }
    Backend::check_launch();
  }
};

template<class Backend, class Contract>
void bind(sdk::Registry &registry, const std::string &id) {
  registry.add<Contract>({id, Contract::hash,
      [](const Context &ctx, const typename Contract::Args &a, const typename Contract::Attrs &) {
        if (ctx.device.type() != Backend::device || !ctx.stream || !Backend::current(ctx))
          return Support::No("Mask indexing needs the owning device and stream");
        if (!a.input.IsContiguous() || !a.out.IsContiguous())
          return Support::No("Mask indexing requires contiguous tensors");
        return Support::Yes();
      },
      [](const Context &, const typename Contract::Args &, const typename Contract::Attrs &) {
        return std::make_unique<Plan<Backend, Contract>>();
      }, Backend::device});
  registry.set_default<Contract>(Backend::device, id);
}

template<class Backend>
void add(sdk::Registry &registry, const std::string &prefix) {
  bind<Backend, Equal>(registry, prefix + ".equal_int64_scalar:" + Equal::hash);
  bind<Backend, Indices>(registry, prefix + ".bool_row_indices:" + Indices::hash);
}
} // namespace infini::ops::cuda_style::mask_indices
