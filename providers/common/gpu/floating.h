#pragma once
#include "half.h"

namespace {
// The public contract checks relationships between the operands. Each view
// keeps its own storage precision, including optional FP32 statistics.
struct Floating : View {
  enum Storage { F16, BF16, F32, F64 } storage = F32;
  Floating() = default;
  explicit Floating(const Tensor &t) : View(t),
      storage(t.dtype() == DataType::kFloat16 ? F16 : t.dtype() == DataType::kBFloat16 ? BF16 :
              t.dtype() == DataType::kFloat64 ? F64 : F32) {}
  explicit Floating(const std::optional<Tensor> &t) : Floating(t ? Floating(*t) : Floating()) {}
  __device__ float read(Size i, float missing = 0) const {
    if (!ptr) return missing;
    if (storage == F16) return float(at<__half>(i));
    if (storage == BF16) return float(at<BFloat>(i));
    if (storage == F64) return float(at<double>(i));
    return at(i);
  }
  __device__ float rounded(float x) const {
    if (storage == F16) return float(__half(x));
    if (storage == BF16) return float(BFloat(x));
    return x;
  }
  __device__ void write(Size i, float x) const {
    if (storage == F16) at<__half>(i) = __half(x);
    else if (storage == BF16) at<BFloat>(i) = BFloat(x);
    else if (storage == F64) at<double>(i) = double(x);
    else at(i) = x;
  }
};

template<class C> struct FloatingKernel : sdk::Implementation<C> {
  using Args = typename C::Args;
  static Support domain(const Context &ctx, const Args &a, const Tensor *indices = nullptr,
                        DataType index_type = DataType::kInt64, const Tensor *wide = nullptr) {
    bool ok = current(ctx.device.index());
    C::visit_tensors(a, [&](const char *, const Tensor &t, std::string_view) {
      const auto dt = t.dtype();
      const bool supported = &t == indices ? dt == index_type :
          dt == DataType::kFloat32 || dt == DataType::kFloat16 || dt == DataType::kBFloat16 ||
          (&t == wide && dt == DataType::kFloat64);
      ok = ok && supported && t.ndim() <= 5 && t.device() == ctx.device &&
           std::all_of(t.strides().begin(), t.strides().end(), [](auto s) { return s >= 0; });
    });
    return ok ? Support::Yes() : Support::No("unsupported floating storage, rank or device");
  }
};
} // namespace
