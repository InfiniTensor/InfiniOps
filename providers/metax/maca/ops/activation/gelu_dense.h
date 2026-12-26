#pragma once

#include "../../common/primary_handle.h"
#include "../../stream_context.h"
#include "gelu_backward/bf16.h"
#include <infini/ops/source_provider.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
using namespace infini::ops;
using metax::gelu_backward::Pack;

template <bool Backward, int Width>
__global__ void dense_gelu(const Pack<Width> *input, const Pack<Width> *grad,
                           Pack<Width> *output, std::size_t packs) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < packs;
       i += gridDim.x * blockDim.x) {
    const auto xs = input[i];
    Pack<Width> gs, ys;
    if constexpr (Backward) gs = grad[i];
#pragma unroll
    for (int j = 0; j < Width; ++j) {
      const float x = float(xs.v[j]);
      if constexpr (Backward) {
        const float derivative = metax::gelu_backward::derivative<false>(x);
        ys.v[j] = __float2bfloat16_rn(float(gs.v[j]) * derivative);
      } else {
        // Match the pinned GeluInfinilmExact FP32 multiplication order.
        const float y = 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
        ys.v[j] = __float2bfloat16_rn(y);
      }
    }
    output[i] = ys;
  }
}

template <class Op, bool Backward>
struct DenseGelu final : sdk::Implementation<Op> {
  using Args = typename Op::Args;
  using Attrs = typename Op::Attrs;

  const metax::ContextIdentity owner = metax::current_context();

  static Support supports(const Context &ctx, const Args &a, const Attrs &attrs) {
    if (attrs.tanh_approximation || a.input.dtype() != DataType::kBFloat16)
      return Support::No("MetaX dense GELU requires BF16 and exact erf mode");
    if (!metax::owns_stream(ctx) || !metax::current_context().context)
      return Support::No("MetaX exact BF16 GELU requires an active stream");
    bool dense = true;
    Op::visit_tensors(a, [&](const char *, const Tensor &t, std::string_view) {
      dense = dense && t.IsContiguous();
    });
    return dense ? Support::Yes() : Support::No("MetaX BF16 GELU requires dense tensors");
  }

  Support binding_support(const Context &) const override {
    return owner.context && owner == metax::current_context()
               ? Support::Yes() : Support::No("MetaX dense GELU context changed");
  }

  template <int Width>
  static void launch(mcStream_t stream, const void *x, const void *grad, void *out, std::size_t n) {
    constexpr unsigned threads = 256;
    const auto packs = n / Width;
    const auto blocks = unsigned(std::min<std::size_t>(65535, 1 + (packs - 1) / threads));
    dense_gelu<Backward, Width><<<blocks, threads, 0, stream>>>(
        static_cast<const Pack<Width> *>(x), static_cast<const Pack<Width> *>(grad),
        static_cast<Pack<Width> *>(out), packs);
  }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    const auto n = a.input.numel();
    if (!n) return;
    const void *x = a.input.data(), *grad = nullptr;
    void *out;
    if constexpr (Backward) {
      grad = a.grad_output.data();
      out = const_cast<void *>(a.grad_input.data());
    } else {
      out = const_cast<void *>(a.out.data());
    }
    // Rebinding a prepared plan can change alignment on every call.
    constexpr int width = 8;
    const auto bits = reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(grad) |
                      reinterpret_cast<std::uintptr_t>(out);
    const auto stream = static_cast<mcStream_t>(ctx.stream);
    metax_training::Backend::check_launch();
    if (n % width == 0 && bits % alignof(Pack<width>) == 0)
      launch<width>(stream, x, grad, out, n);
    else
      launch<1>(stream, x, grad, out, n);
    metax_training::Backend::check_launch();
  }
};
} // namespace
