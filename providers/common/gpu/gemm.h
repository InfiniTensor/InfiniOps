#pragma once
#include "precision.h"
#include <infini/ops/contracts/gemm.h>

namespace {
// Keep contiguous FP32 batched products free of per-element stride decoding
// and storage conversions. count still distinguishes a broadcast matrix.
struct DenseFloat {
  float *ptr;
  Size count;
  explicit DenseFloat(const Tensor &t)
      : ptr(static_cast<float *>(const_cast<void *>(t.data()))), count(t.numel()) {}
  __device__ float read(Size i) const { return ptr[i]; }
  __device__ void write(Size i, float x) const { ptr[i] = x; }
};

template<class V, class Real>
__global__ void compute(V x, V w, V y, Size m, Size cols, Size k, bool ta, bool tb, Real alpha, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const Size batch = i / cols / m, r = i / cols % m, c = i % cols;
    const Size left = x.count == m * k ? 0 : batch * m * k;
    const Size right = w.count == k * cols ? 0 : batch * k * cols;
    Real sum = 0;
    for (Size j = 0; j < k; ++j)
      sum += x.read(left + (ta ? j * m + r : r * k + j)) *
             w.read(right + (tb ? c * k + j : j * cols + c));
    y.write(i, alpha * sum);
  }
}

struct Native final : PrecisionKernel<contracts::Gemm> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    const auto k = a.a.size(v.trans_a.value_or(0) ? -2 : -1);
    if ((a.y.ndim() != 3 && a.y.dtype() == DataType::kFloat32) || !k || a.y.numel() > (1u << 24) / k)
      return Support::No("small batched or low-precision GEMM only");
    return domain(ctx, a);
  }
  template<class V, class Real>
  static void launch(const Context &ctx, const Args &a, const Attrs &v) {
    const Size n = a.y.numel();
    if (!n) return;
    compute<V, Real><<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        V(a.a), V(a.b), V(a.y), a.y.size(-2), a.y.size(-1),
        a.a.size(v.trans_a.value_or(0) ? -2 : -1), v.trans_a.value_or(0), v.trans_b.value_or(0),
        v.alpha.value_or(1.f), n);
    check_launch();
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (a.a.dtype() == DataType::kFloat64) launch<FP64View, double>(ctx, a, v);
    else if (a.a.dtype() == DataType::kFloat32 && a.b.dtype() == DataType::kFloat32 &&
             a.y.dtype() == DataType::kFloat32 && a.a.IsContiguous() &&
             a.b.IsContiguous() && a.y.IsContiguous())
      launch<DenseFloat, float>(ctx, a, v);
    else launch<Floating, float>(ctx, a, v);
  }
};
} // namespace
