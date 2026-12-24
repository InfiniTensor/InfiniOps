#pragma once

#include <infini/ops/contracts/stable_sort.h>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>

namespace infini::ops::cuda_style::stable_sort {
using Contract = contracts::StableSort;
using I = std::int64_t;

// One cooperative block merges sorted runs of source indices. Input keys
// never move. The two disjoint outputs double as permutation buffers until
// the final gather. The validated byte span bounds all 2*width additions.
__global__ void stable_sort_kernel(const I *keys, I *values, I *indices, I n, bool descending) {
  for (I i = threadIdx.x; i < n; i += blockDim.x) indices[i] = i;
  __syncthreads();
  I *src = indices;
  I *dst = values;
  for (I width = 1; width < n; width *= 2) {
    for (I i = threadIdx.x; i < n; i += blockDim.x) {
      const I base = (i / (2 * width)) * (2 * width);
      const I mid = base + width < n ? base + width : n;
      const I end = mid + width < n ? mid + width : n;
      const bool left = i < mid;
      const I own = left ? base : mid;
      const I other = left ? mid : base;
      const I source = src[i];
      const I key = keys[source];
      // The original index breaks ties, including for descending order.
      // Rank in the merged run equals local rank plus rank in the other run.
      I lo = other, hi = left ? end : mid;
      while (lo < hi) {
        const I j = lo + (hi - lo) / 2;
        const I peer = src[j];
        const I value = keys[peer];
        const bool before = value == key ? peer < source
                                         : (descending ? value > key : value < key);
        if (before) lo = j + 1;
        else hi = j;
      }
      dst[base + (i - own) + (lo - other)] = source;
    }
    __syncthreads();
    I *previous_source = src;
    src = dst;
    dst = previous_source;
  }
  if (src != indices) {
    for (I i = threadIdx.x; i < n; i += blockDim.x) indices[i] = src[i];
    __syncthreads();
  }
  for (I i = threadIdx.x; i < n; i += blockDim.x) values[i] = keys[indices[i]];
}

template<class Backend>
class Plan final : public sdk::Implementation<Contract> {
 public:
  bool capture_safe() const override { return false; }

  void execute(const Context &ctx, const Contract::Args &a,
               const Contract::Attrs &attrs) override {
    const auto n = a.input.numel();
    if (!n) return;
    stable_sort_kernel<<<1, 256, 0, static_cast<typename Backend::Stream>(ctx.stream)>>>(
        static_cast<const I *>(a.input.data()),
        static_cast<I *>(const_cast<void *>(a.values.data())),
        static_cast<I *>(const_cast<void *>(a.indices.data())),
        static_cast<I>(n), attrs.descending);
    Backend::check_launch();
  }
};

template<class Backend>
void add(sdk::Registry &registry, const char *name) {
  const auto id = std::string(name) + ":" + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
      [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &) {
        if (ctx.device.type() != Backend::device || !ctx.stream || !Backend::current(ctx))
          return Support::No("StableSort needs the owning device and stream");
        if (a.input.numel() > std::numeric_limits<std::ptrdiff_t>::max() / sizeof(I))
          return Support::No("StableSort vector exceeds addressable span");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<Plan<Backend>>();
      }, Backend::device});
  registry.set_default<Contract>(Backend::device, id);
}
} // namespace infini::ops::cuda_style::stable_sort
