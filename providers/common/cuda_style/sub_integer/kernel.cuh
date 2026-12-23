#pragma once

#include <infini/ops/contracts/sub_integer.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace infini::ops::cuda_style::sub_integer {
using Contract = contracts::SubInteger;

// Unsigned arithmetic preserves the contract's modular result at signed extrema.
template<class Word>
__global__ void subtract(const Word *lhs, const Word *rhs, Word *out, std::size_t n) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += std::size_t(gridDim.x) * blockDim.x)
    out[i] = lhs[i] - rhs[i];
}

template<class Backend>
class Plan final : public sdk::Implementation<Contract> {
  template<class Word>
  static void run(const Context &ctx, const Contract::Args &a) {
    const auto n = a.out.numel();
    if (!n) return;
    const unsigned grid = std::min<std::size_t>(1 + (n - 1) / 256, 65535);
    subtract<<<grid, 256, 0, static_cast<typename Backend::Stream>(ctx.stream)>>>(
        static_cast<const Word *>(a.input.data()), static_cast<const Word *>(a.other.data()),
        static_cast<Word *>(const_cast<void *>(a.out.data())), n);
    Backend::check_launch();
  }

public:
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    if (a.out.dtype() == DataType::kInt32)
      run<std::uint32_t>(ctx, a);
    else
      run<std::uint64_t>(ctx, a);
  }
};

template<class Backend>
void add(sdk::Registry &registry, const char *name) {
  const auto id = std::string(name) + ":" + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &) {
      if (ctx.device.type() != Backend::device || !ctx.stream || !Backend::current(ctx))
        return Support::No("SubInteger needs the active device and stream");
      for (const auto *t : {&a.input, &a.other, &a.out})
        if (t->device() != ctx.device || !t->IsContiguous() || t->shape() != a.out.shape())
          return Support::No("SubInteger requires matching dense shapes on one device");
      if (a.out.numel() > std::numeric_limits<std::ptrdiff_t>::max() / sizeof(std::uint64_t))
        return Support::No("SubInteger tensor exceeds addressable span");
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &, const Contract::Attrs &) {
      return std::make_unique<Plan<Backend>>();
    }, Backend::device});
  registry.set_default<Contract>(Backend::device, id);
}
} // namespace infini::ops::cuda_style::sub_integer
