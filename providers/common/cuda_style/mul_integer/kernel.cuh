#pragma once

#include "../pointwise_layout.h"
#include <infini/ops/contracts/mul_integer.h>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>

namespace infini::ops::cuda_style::mul_integer {
using Contract = contracts::MulInteger;
using Layout = PointwiseLayout<3>;

// The unsigned storage type gives exactly the low N product bits at signed extrema.
template<class Word>
__global__ void multiply(const Word *lhs, const Word *rhs, Word *out,
                         Layout layout, Tensor::Size rank, Tensor::Size n) {
  for (Tensor::Size i = Tensor::Size(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += Tensor::Size(gridDim.x) * blockDim.x) {
    Tensor::Size offsets[3]{};
    layout.offsets(i, rank, offsets);
    out[offsets[0]] = lhs[offsets[1]] * rhs[offsets[2]];
  }
}

template<class Backend>
class Plan final : public sdk::Implementation<Contract> {
  Layout layout_{};

  void operand(const Tensor &input, Tensor::Size rank, unsigned slot) {
    const auto pad = rank - input.ndim();
    for (Tensor::Size i = 0; i < input.ndim(); ++i)
      if (input.size(i) != 1) layout_.strides[slot][i + pad] = input.stride(i);
  }

  template<class Word>
  void run(const Context &ctx, const Contract::Args &a) const {
    const auto n = a.out.numel();
    if (!n) return;
    const unsigned grid = std::min<std::size_t>(1 + (n - 1) / 256, 65535);
    multiply<<<grid, 256, 0, static_cast<typename Backend::Stream>(ctx.stream)>>>(
        static_cast<const Word *>(a.input.data()), static_cast<const Word *>(a.other.data()),
        static_cast<Word *>(const_cast<void *>(a.out.data())), layout_, a.out.ndim(), n);
    Backend::check_launch();
  }

public:
  explicit Plan(const Contract::Args &a) {
    layout_.assign(a.out);
    operand(a.input, a.out.ndim(), 1);
    operand(a.other, a.out.ndim(), 2);
  }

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
        return Support::No("MulInteger requires a stream on the active device");
      if (a.input.device() != ctx.device || a.other.device() != ctx.device || a.out.device() != ctx.device)
        return Support::No("MulInteger requires all tensors on the active device");
      if (!Layout::fits(a.out))
        return Support::No("MulInteger requires rank <= 4 and at most UINT32_MAX elements");
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &a, const Contract::Attrs &) {
      return std::make_unique<Plan<Backend>>(a);
    }, Backend::device});
  registry.set_default<Contract>(Backend::device, id);
}
} // namespace infini::ops::cuda_style::mul_integer
