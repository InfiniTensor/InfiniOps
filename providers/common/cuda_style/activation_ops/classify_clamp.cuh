#pragma once

#include <infini/ops/contracts/clamp_scalar.h>
#include <infini/ops/contracts/is_inf.h>
#include <infini/ops/contracts/is_nan.h>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <cmath>

namespace infini::ops::cuda_style::classify_clamp {
template<class Op> constexpr bool clip = std::is_same_v<Op, contracts::ClampScalar>;

template<class Backend, class Op>
Support supports(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &) {
  const auto valid = [&](const Tensor &t, DataType dtype) {
    return t.device() == ctx.device && t.dtype() == dtype && t.IsContiguous();
  };
  if (!valid(a.input, DataType::kFloat32) ||
      !valid(a.out, clip<Op> ? DataType::kFloat32 : DataType::kBool) ||
      !(ctx.stream && Backend::current(ctx)))
    return Support::No("Expected contiguous tensors on the owning device and stream");
  return Support::Yes();
}

template<class Op>
__global__ void apply(const void *src, void *dst, std::uint64_t n,
                      float lower, float upper) {
  for (std::uint64_t i = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += std::uint64_t(blockDim.x) * gridDim.x) {
    {
      const auto x = static_cast<const float *>(src)[i];
      if constexpr (clip<Op>) {
        const auto y = x < lower ? lower : x;
        static_cast<float *>(dst)[i] = y > upper ? upper : y;
      } else {
        static_cast<bool *>(dst)[i] = std::is_same_v<Op, contracts::IsNan> ? isnan(x) : isinf(x);
      }
    }
  }
}

template<class Backend, class Op>
class Plan final : public sdk::Implementation<Op> {
 public:
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const typename Op::Args &a,
               const typename Op::Attrs &attrs) override {
    const std::uint64_t n = a.input.numel();
    if (!n) return;
    const unsigned threads = 256;
    const auto blocks = static_cast<unsigned>(std::min<std::uint64_t>(65535, 1+(n-1)/threads));
    float lower = 0, upper = 0;
    if constexpr (clip<Op>) {
      lower = static_cast<float>(attrs.lower);
      upper = static_cast<float>(attrs.upper);
    }
    apply<Op><<<blocks, threads, 0, static_cast<typename Backend::Stream>(ctx.stream)>>>(
        a.input.data(), const_cast<void *>(a.out.data()), n, lower, upper);
    Backend::check_launch();
  }
};

template<class Backend, class Op>
void add(sdk::Registry &registry, const std::string &id) {
  constexpr auto device = Backend::device;
  registry.add<Op>({id, Op::hash, supports<Backend, Op>,
      [](const Context &, const typename Op::Args &, const typename Op::Attrs &) {
        return std::make_unique<Plan<Backend, Op>>();
      }, device});
  registry.set_default<Op>(device,id);
}
template<class Backend>
void install_all(sdk::Registry &registry, const std::string &prefix) {
  add<Backend, contracts::IsNan>(registry,prefix + ".is_nan");
  add<Backend, contracts::IsInf>(registry,prefix + ".is_inf");
  add<Backend, contracts::ClampScalar>(registry,prefix + ".clamp_scalar");
}
} // namespace infini::ops::cuda_style::classify_clamp
