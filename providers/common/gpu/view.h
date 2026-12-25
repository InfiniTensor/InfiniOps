#pragma once
#include <infini/ops/source_provider.h>
#include <algorithm>
#include <cmath>

namespace {
using namespace infini::ops;
#ifdef INFINIOPS_MACA_VIEW
using Stream = mcStream_t;
inline bool current(int index) {
  int device = -1;
  return mcGetDevice(&device) == mcSuccess && device == index;
}
inline void check_launch() {
  const auto rc = mcPeekAtLastError();
  if (rc != mcSuccess) throw std::runtime_error(mcGetErrorString(rc));
}
#else
using Stream = cudaStream_t;
inline bool current(int index) {
  int device = -1;
  return cudaGetDevice(&device) == cudaSuccess && device == index;
}
inline void check_launch() {
  const auto rc = cudaPeekAtLastError();
  if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
#endif

// By-value metadata keeps kernels independent of workspace lifetimes.
using Size = std::size_t;
struct View {
  void *ptr{};
  Size sizes[5]{}, strides[5]{}, rank{}, count{};
  View() = default;
  explicit View(const Tensor &t) : ptr(const_cast<void *>(t.data())), rank(t.ndim()), count(t.numel()) {
    for (Size i = 0; i < rank; ++i) {
      sizes[i] = t.size(i);
      strides[i] = t.strides()[i];
    }
  }
  explicit View(const std::optional<Tensor> &t) : View(t ? View(*t) : View()) {}
  __device__ Size offset(Size i) const {
    Size k = 0;
    for (Size d = rank; d-- > 0;) {
      k += (i % sizes[d]) * strides[d];
      i /= sizes[d];
    }
    return k;
  }
  template<class T = float> __device__ T &at(Size i) const {
    return static_cast<T *>(ptr)[offset(i)];
  }
  __device__ float get(Size i, float missing) const { return ptr ? at(i) : missing; }
};

template<class C> struct Strided : sdk::Implementation<C> {
  using Args = typename C::Args;
  static Support domain(const Context &ctx, const Args &a, const Tensor *special = nullptr,
                        DataType type = DataType::kFloat32) {
    bool ok = current(ctx.device.index());
    C::visit_tensors(a, [&](const char *, const Tensor &t, std::string_view) {
      ok = ok && t.ndim() <= 5 && t.dtype() == (&t == special ? type : DataType::kFloat32) &&
           std::all_of(t.strides().begin(), t.strides().end(), [](auto s) { return s >= 0; });
    });
    return ok ? Support::Yes() : Support::No("strided kernel requires active device, supported dtype and rank <=5");
  }
};
inline unsigned blocks(Size n) { return unsigned(std::min<Size>(65535, 1 + (n - 1) / 256)); }
} // namespace
