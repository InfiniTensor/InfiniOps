#pragma once
#include "../floating.h"
#include <cstdint>

namespace {
// Tensor ranks, dtype relationships, aliasing and numerical domains are
// validated by the public contract. The launch adapter only checks storage.
template<class C> struct RoutedKernel : sdk::Implementation<C> {
  static Support supports(const Context &ctx, const typename C::Args &a,
                          const typename C::Attrs &) {
    bool ok = current(ctx.device.index());
    C::visit_tensors(a, [&](const char *, const Tensor &t, std::string_view) {
      ok = ok && t.ndim() <= 5 && t.device() == ctx.device &&
           std::all_of(t.strides().begin(), t.strides().end(), [](auto s) { return s >= 0; });
    });
    return ok ? Support::Yes() : Support::No("expected active device and nonnegative strides, rank <= 5");
  }
};

struct IndexView : View {
  DataType type = DataType::kInt32;
  IndexView() = default;
  explicit IndexView(const Tensor &t) : View(t), type(t.dtype()) {}
  explicit IndexView(const std::optional<Tensor> &t) : IndexView(t ? IndexView(*t) : IndexView()) {}
  __device__ int64_t read(Size i) const {
    if (type == DataType::kInt64) return at<int64_t>(i);
    if (type == DataType::kUInt32) return at<uint32_t>(i);
    return at<int32_t>(i);
  }
  __device__ void write(Size i, int64_t value) const {
    if (type == DataType::kInt64) at<int64_t>(i) = value;
    else if (type == DataType::kUInt32) at<uint32_t>(i) = uint32_t(value);
    else at<int32_t>(i) = int32_t(value);
  }
};

__device__ inline Size worker() { return Size(blockIdx.x) * blockDim.x + threadIdx.x; }
__device__ inline Size workers() { return Size(gridDim.x) * blockDim.x; }
__device__ inline float logistic(float x) { return 1.f / (1.f + expf(-x)); }
} // namespace
