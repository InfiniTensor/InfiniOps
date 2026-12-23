#pragma once

#include <infini/ops/contracts/floor_divide_integer_scalar.h>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace infini::ops::cuda_style::floor_divide_integer_scalar {
using Contract = contracts::FloorDivideIntegerScalar;

template <class T>
__global__ void floor_divide_integer_scalar(const T *input, std::int64_t divisor,
                          T *out, std::size_t n) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += std::size_t(gridDim.x) * blockDim.x) {
    // Positive divisor prevents INT64_MIN/-1. Correct truncation only for
    // negative non-exact quotients. In particular INT64_MIN/1 stays exact.
    const std::int64_t value = input[i];
    out[i] = static_cast<T>(value / divisor - (value % divisor < 0));
  }
}

template <class Backend, class T>
void launch(const Context &ctx, const Contract::Args &a, std::int64_t divisor) {
  const auto n = a.out.numel();
  if (!n) return;
  constexpr unsigned threads = 256;
  const auto blocks = unsigned(std::min<std::size_t>(1 + (n - 1) / threads, 65535));
  floor_divide_integer_scalar<T><<<blocks, threads, 0, static_cast<typename Backend::Stream>(ctx.stream)>>>(
      static_cast<const T *>(a.input.data()), divisor,
      static_cast<T *>(const_cast<void *>(a.out.data())), n);
  Backend::check_launch();
}

template<class Backend>
class Plan final : public sdk::Implementation<Contract> {
public:
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &a,
               const Contract::Attrs &attrs) override {
    switch (a.out.dtype()) {
    case DataType::kInt32: return launch<Backend, std::int32_t>(ctx, a, attrs.divisor);
    case DataType::kInt64: return launch<Backend, std::int64_t>(ctx, a, attrs.divisor);
    default: throw std::invalid_argument("unsupported FloorDivideIntegerScalar dtype");
    }
  }
};

template<class Backend>
void add(sdk::Registry &registry, const char *name) {
  const auto id = std::string(name) + ":" + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
      [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &) {
        if (ctx.device.type() != Backend::device || !ctx.stream || !Backend::current(ctx))
          return Support::No("FloorDivideIntegerScalar needs the owning device and stream");
        if (!a.input.IsContiguous() || !a.out.IsContiguous())
          return Support::No("FloorDivideIntegerScalar requires contiguous tensors");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<Plan<Backend>>();
      }, Backend::device});
  registry.set_default<Contract>(Backend::device, id);
}
} // namespace infini::ops::cuda_style::floor_divide_integer_scalar
