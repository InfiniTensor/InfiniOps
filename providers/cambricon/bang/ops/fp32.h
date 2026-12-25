#pragma once
#include "device.h"

struct BangView {
  float *data;
  int shape[5], stride[5], rank;
};

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_func__ int offset_of(const BangView &t, int i) {
  int offset = 0;
  for (int d = t.rank - 1; d >= 0; --d) {
    offset += i % t.shape[d] * t.stride[d];
    i /= t.shape[d];
  }
  return offset;
}
} // namespace
#else
namespace {
template<class C> struct FloatKernel : sdk::Implementation<C> {
  using Args = typename C::Args;
  using Attrs = typename C::Attrs;
  static Support domain(const Context &ctx, const Args &a, bool dense = true) {
    bool good = active_queue(ctx);
    C::visit_tensors(a, [&](const char *, const Tensor &t, std::string_view) {
      good = good && t.device() == ctx.device && t.dtype() == DataType::kFloat32 &&
             t.numel() <= (1u << 24) && (dense ? t.IsContiguous() : t.ndim() <= 5);
      if (dense || !good) return;
      std::int64_t bound = 0;
      for (std::size_t d = 0; d < t.ndim(); ++d) {
        const auto stride = t.strides()[d];
        if (t.size(d) > INT32_MAX || stride < 0 || stride > INT32_MAX) { good = false; return; }
        if (t.size(d)) bound += (std::int64_t(t.size(d)) - 1) * stride;
        if (bound > INT32_MAX) { good = false; return; }
      }
    });
    return good ? Support::Yes() : Support::No("BANG requires small FP32 tensors with supported layout");
  }
};
inline float *fp32(const Tensor &t) { return static_cast<float *>(output_of(t)); }
inline float *fp32(const std::optional<Tensor> &t) { return t ? fp32(*t) : nullptr; }
inline BangView view(const Tensor &t) {
  BangView v{};
  v.data = fp32(t);
  v.rank = t.ndim();
  for (int i = 0; i < v.rank; ++i) {
    v.shape[i] = t.size(i);
    v.stride[i] = t.strides()[i];
  }
  return v;
}
inline BangView view(const std::optional<Tensor> &t) { return t ? view(*t) : BangView{}; }
} // namespace
#endif
