#pragma once

#include <dlfcn.h>

#include <cmath>
#include <cstdlib>

#include "base/fused_mhc.h"

namespace infini::ops {

template <>
class Operator<FusedMhc, Device::Type::kCambricon> : public FusedMhc {
 public:
  bool capture_safe() const override { return true; }

  static bool supports(const Tensor x, const Tensor residual_in,
                       const Tensor post_in, const Tensor comb_in,
                       const Tensor hc_fn, const Tensor hc_scale,
                       const Tensor hc_base, const Tensor gamma,
                       int64_t sinkhorn_iter, double eps, Tensor norm_out,
                       Tensor residual_out, Tensor post_out, Tensor comb_out) {
    if (x.device().type() != Device::Type::kCambricon ||
        x.device().index() < 0 || x.ndim() != 2 || x.size(0) == 0 ||
        x.size(1) != 4096 || !std::isfinite(eps) || eps <= 0.0 ||
        sinkhorn_iter < 1 || sinkhorn_iter > 1024 || !bridge()) {
      return false;
    }
    const auto rows = x.size(0), hidden = x.size(1);
    const auto contiguous = [&](const Tensor& tensor, DataType dtype,
                                Tensor::Shape shape) {
      return tensor.device() == x.device() && tensor.data() &&
             tensor.IsContiguous() && tensor.dtype() == dtype &&
             tensor.shape() == shape;
    };
    constexpr auto bf16 = DataType::kBFloat16;
    constexpr auto f32 = DataType::kFloat32;
    return contiguous(x, bf16, {rows, hidden}) &&
           contiguous(residual_in, bf16, {rows, 4, hidden}) &&
           contiguous(post_in, f32, {rows, 4}) &&
           contiguous(comb_in, f32, {rows, 4, 4}) &&
           contiguous(hc_fn, bf16, {24, 4 * hidden}) &&
           contiguous(hc_scale, f32, {3}) && contiguous(hc_base, f32, {24}) &&
           contiguous(gamma, bf16, {hidden}) &&
           contiguous(norm_out, bf16, {rows, hidden}) &&
           contiguous(residual_out, bf16, {rows, 4, hidden}) &&
           contiguous(post_out, f32, {rows, 4}) &&
           contiguous(comb_out, f32, {rows, 4, 4});
  }

  Operator(const Tensor x, const Tensor residual_in, const Tensor post_in,
           const Tensor comb_in, const Tensor hc_fn, const Tensor hc_scale,
           const Tensor hc_base, const Tensor gamma, int64_t sinkhorn_iter,
           double eps, Tensor norm_out, Tensor residual_out, Tensor post_out,
           Tensor comb_out)
      : FusedMhc(x, residual_in, post_in, comb_in, hc_fn, hc_scale, hc_base,
                 gamma, sinkhorn_iter, eps, norm_out, residual_out, post_out,
                 comb_out),
        device_(x.device()) {}

  void operator()(const Tensor x, const Tensor residual_in,
                  const Tensor post_in, const Tensor comb_in,
                  const Tensor hc_fn, const Tensor hc_scale,
                  const Tensor hc_base, const Tensor gamma,
                  int64_t sinkhorn_iter, double eps, Tensor norm_out,
                  Tensor residual_out, Tensor post_out,
                  Tensor comb_out) const override {
    if (x.device() != device_ ||
        !supports(x, residual_in, post_in, comb_in, hc_fn, hc_scale, hc_base,
                  gamma, sinkhorn_iter, eps, norm_out, residual_out, post_out,
                  comb_out)) {
      throw std::invalid_argument("Invalid Cambricon fused_mhc arguments");
    }
    const auto input = [](const Tensor& tensor) {
      return const_cast<void*>(tensor.data());
    };
    void* pointers[] = {
        input(x),        input(residual_in),  input(hc_fn),    input(gamma),
        input(post_in),  input(comb_in),      input(hc_scale), input(hc_base),
        norm_out.data(), residual_out.data(), post_out.data(), comb_out.data()};
    if (bridge()(stream_, pointers, x.size(0), device_.index(), sinkhorn_iter,
                 eps) != 0) {
      throw std::runtime_error("Cambricon fused_mhc execution failed");
    }
  }

 private:
  using Bridge = int (*)(void*, void**, int64_t, int, int64_t, double);

  static Bridge bridge() {
    static const Bridge function = [] {
      const auto* path = std::getenv("INFINIOPS_CAMBRICON_TMO_LIBRARY");
      if (!path || !*path) return Bridge{};
      // Keep the provider resident for the lifetime of all captured graphs.
      void* library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
      if (!library) return Bridge{};
      return reinterpret_cast<Bridge>(
          dlsym(library, "infiniops_cambricon_fused_mhc"));
    }();
    return function;
  }

  Device device_;
};

}  // namespace infini::ops
