#ifndef INFINI_OPS_HYGON_MATMUL_KERNEL_H_
#define INFINI_OPS_HYGON_MATMUL_KERNEL_H_
#include <climits>
#include <memory>

#include "m16_aot.h"
#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/ops/gemm/cublas.h"
#include "native/cuda/hygon/runtime_.h"
#include "native/cuda/ops/matmul/kernel.h"

namespace infini::ops {
// A wave covers four adjacent columns and sixteen contraction positions.
// Four waves share the K reduction, avoiding one CTA and eight barriers per
// individual output of the generic strided Matmul implementation.
template <typename T>
__global__ __launch_bounds__(256) void HygonSmallRowMatmul(
    const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ y, int k,
    int n, int b_stride) {
  using Convert = Caster<Device::Type::kHygon>;
  const int lane = threadIdx.x & 63;
  const int wave = threadIdx.x / 64;
  const int local_col = lane & 3;
  const int col = blockIdx.x * 4 + local_col;
  float value = 0.0f;
  if (col < n) {
    for (int row = threadIdx.x / 4; row < k; row += 64) {
      const float av = Convert::template Cast<float>(a[row]);
      const float bv = Convert::template Cast<float>(
          b[static_cast<std::size_t>(row) * b_stride + col]);
      value += av * bv;
    }
  }
#pragma unroll
  for (int delta = 32; delta >= 4; delta /= 2)
    value += __shfl_down_sync(0xffffffffffffffffull, value, delta, 64);
  __shared__ float partial[16];
  if (lane < 4) partial[wave * 4 + lane] = value;
  __syncthreads();
  if (threadIdx.x < 4 && col < n) {
    const float sum = (partial[local_col] + partial[4 + local_col]) +
                      (partial[8 + local_col] + partial[12 + local_col]);
    y[col] = Convert::template Cast<T>(sum);
  }
}

template <>
class Operator<Matmul, Device::Type::kHygon>
    : public CudaMatmul<Runtime<Device::Type::kHygon>> {
  using Base = CudaMatmul<Runtime<Device::Type::kHygon>>;
  using Fast = Operator<Gemm, Device::Type::kHygon>;

 public:
  Operator(Tensor a, Tensor b, Tensor y) : Base(a, b, y), m16_plan_(a, b, y) {
    const bool reduced =
        y.dtype() == DataType::kFloat16 || y.dtype() == DataType::kBFloat16;
    if (reduced && Matrix(a) && Matrix(b) && Matrix(y) &&
        (a.size(0) >= 8 || a.size(0) == 1) && a.size(1) >= 512 &&
        b.size(1) >= 512 && a.size(1) == b.size(0) && y.size(0) == a.size(0) &&
        y.size(1) == b.size(1)) {
      fast_ = std::make_unique<Fast>(a, b, y);
      small_row_ = a.size(0) == 1 && a.size(1) <= 1024 && a.stride(1) == 1 &&
                   b.stride(1) == 1 && y.stride(1) == 1;
    }
  }
  bool capture_safe() const override { return true; }
  void operator()(Tensor a, Tensor b, Tensor y) const override {
    if (m16_plan_.run(a, b, y, stream_)) return;
    if (fast_ && !Overlap(a, y) && !Overlap(b, y)) {
      if (small_row_) {
        DispatchFunc<Device::Type::kHygon, AllFloatTypes>(
            y.dtype(),
            [&](auto tag) {
              using T = typename decltype(tag)::type;
              HygonSmallRowMatmul<T><<<(b.size(1) + 3) / 4, 256, 0,
                                       static_cast<cudaStream_t>(stream_)>>>(
                  static_cast<const T*>(a.data()),
                  static_cast<const T*>(b.data()), static_cast<T*>(y.data()),
                  a.size(1), b.size(1), b.stride(0));
            },
            "HygonSmallRowMatmul");
        return;
      }
      fast_->set_stream(stream_);
      (*fast_)(a, b, y);
    } else {
      Base::operator()(a, b, y);
    }
  }

 private:
  static bool Matrix(const Tensor& t) {
    if (t.shape().size() != 2) return false;
    for (int i = 0; i < 2; ++i)
      if (!t.size(i) || t.size(i) > INT_MAX || t.stride(i) <= 0 ||
          t.stride(i) > INT_MAX)
        return false;
    // The existing BLAS provider selects row-major whenever the last stride
    // is one. A degenerate column-major view may have both strides equal to
    // one; keep its valid generic path rather than supplying an invalid lda.
    if (t.stride(1) == 1) return t.stride(0) >= t.size(1);
    return t.stride(0) == 1 && t.stride(1) >= t.size(0);
  }
  static bool Overlap(const Tensor& a, const Tensor& b) {
    const auto bytes = [](const Tensor& t) -> uintptr_t {
      return 2 * (1 + (t.size(0) - 1) * t.stride(0) +
                  (t.size(1) - 1) * t.stride(1));
    };
    const auto ap = reinterpret_cast<uintptr_t>(a.data());
    const auto bp = reinterpret_cast<uintptr_t>(b.data());
    return ap <= bp ? bp - ap < bytes(a) : ap - bp < bytes(b);
  }
  hygon_m16_plan::Plan m16_plan_;
  bool small_row_ = false;
  std::unique_ptr<Fast> fast_;
};
}  // namespace infini::ops

#endif
