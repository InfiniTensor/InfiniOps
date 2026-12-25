#pragma once
#include "view.h"
#include <infini/ops/online.h>
#include <infini/ops/contracts/mul.h>
#include <infini/ops/contracts/silu.h>

namespace {
template<bool Product> __global__ void vector_math(const float4 *x, const float4 *y, float4 *out, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    const auto a = x[i];
    if constexpr (Product) {
      const auto b = y[i];
      out[i] = make_float4(a.x*b.x, a.y*b.y, a.z*b.z, a.w*b.w);
    } else {
      out[i] = make_float4(a.x/(1+expf(-a.x)), a.y/(1+expf(-a.y)),
                           a.z/(1+expf(-a.z)), a.w/(1+expf(-a.w)));
    }
  }
}
template<class C, bool Product> struct PackedMath final : sdk::Implementation<C> {
  using Args = typename C::Args;
  using Attrs = typename C::Attrs;
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    bool ok = a.out.numel() && a.out.numel() % 4 == 0 && current(ctx.device.index());
    C::visit_tensors(a, [&](const char *, const Tensor &t, std::string_view) {
      ok = ok && t.dtype() == DataType::kFloat32 && t.shape() == a.out.shape() && t.IsContiguous() &&
           reinterpret_cast<std::uintptr_t>(t.data()) % alignof(float4) == 0;
    });
    return ok ? Support::Yes() : Support::No("vector kernel requires aligned dense equal FP32 operands");
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    const auto n = a.out.numel() / 4;
    const float4 *other = nullptr;
    if constexpr (Product) other = static_cast<const float4 *>(a.other.data());
    vector_math<Product><<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        static_cast<const float4 *>(a.input.data()), other,
        static_cast<float4 *>(const_cast<void *>(a.out.data())), n);
    check_launch();
  }
};
} // namespace
