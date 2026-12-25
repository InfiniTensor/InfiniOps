#pragma once

#include <infini/ops/contracts/sigmoid_backward.h>
#include <infini/ops/contracts/softplus.h>
#include <infini/ops/contracts/softplus_backward.h>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <cmath>

namespace infini::ops::cuda_style::activation_ops {
template<class Op> constexpr bool forward = std::is_same_v<Op, contracts::Softplus>;
template<class Op> constexpr bool sigmoid = std::is_same_v<Op, contracts::SigmoidBackward>;

template<class Backend, class Op>
Support supports(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &) {
  const auto dtype = a.input.dtype();
  if (dtype != DataType::kFloat32 && dtype != DataType::kBFloat16)
    return Support::No("Expected FP32 or BF16");
  const auto valid = [&](const Tensor &t) {
    return t.device() == ctx.device && t.dtype() == dtype && t.IsContiguous();
  };
  if (!valid(a.input) || !(ctx.stream && Backend::current(ctx)))
    return Support::No("Expected contiguous input on the owning device and stream");
  if constexpr (forward<Op>) {
    if (!valid(a.out)) return Support::No("Expected contiguous output");
  } else if (!valid(a.grad_output) || !valid(a.grad_input)) {
    return Support::No("Expected contiguous gradients on the input device");
  }
  return Support::Yes();
}

template<class Op, class T>
__global__ void apply(const T *input, const T *grad, T *out, std::uint64_t n,
                      float beta, float threshold) {
  for (std::uint64_t i = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += std::uint64_t(blockDim.x) * gridDim.x) {
    const float x = float(input[i]);
    float y;
    if constexpr (sigmoid<Op>) {
      // x is the rounded, saved output of the forward sigmoid.
      y = float(grad[i]) * (1.0f - x) * x;
    } else {
      const float z = x * beta;
      if constexpr (forward<Op>) {
        y = z > threshold ? x : log1pf(expf(z)) / beta;
      } else {
        const float g = float(grad[i]);
        if (z > threshold) y = g;
        else {
          const float e = expf(z);
          y = g * e / (e + 1.0f);
        }
      }
    }
    out[i] = T(y);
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
    const void *grad = nullptr;
    void *out;
    float beta = 0, threshold = 0;
    if constexpr (forward<Op>) out = const_cast<void *>(a.out.data());
    else {
      out = const_cast<void *>(a.grad_input.data());
      grad = a.grad_output.data();
    }
    if constexpr (!sigmoid<Op>) {
      beta = static_cast<float>(attrs.beta);
      threshold = static_cast<float>(attrs.threshold);
    }
    auto launch = [&](auto value) {
      using T = decltype(value);
      apply<Op,T><<<blocks,threads,0,static_cast<typename Backend::Stream>(ctx.stream)>>>(
          static_cast<const T *>(a.input.data()), static_cast<const T *>(grad),
          static_cast<T *>(out), n, beta, threshold);
    };
    if (a.input.dtype() == DataType::kBFloat16) launch(typename Backend::BFloat16{});
    else launch(float{});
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
  add<Backend, contracts::SigmoidBackward>(registry,prefix + ".sigmoid_backward");
  add<Backend, contracts::Softplus>(registry,prefix + ".softplus");
  add<Backend, contracts::SoftplusBackward>(registry,prefix + ".softplus_backward");
}
} // namespace infini::ops::cuda_style::activation_ops
