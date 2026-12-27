#pragma once

#include <climits>
#include <stdexcept>
#include <type_traits>

#include "base/i8_gemm.h"
#include "dispatcher.h"
#include "native/cuda/iluvatar/caster.cuh"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/ops/binary_view.h"

namespace infini::ops {
namespace iluvatar_i8 {

// IVCore11 W8A8 uses weight-first scaling through 16 rows, then input-first.
// Keep the combined scales if the first product would overflow FP32.
__device__ inline float ScaleDot(int dot, float sx, float sw, size_t rows,
                                 bool ordered) {
  if (ordered) {
    const float first = float(dot) * (rows <= 16 ? sw : sx);
    if (isfinite(first)) return first * (rows <= 16 ? sx : sw);
  }
  return (sx * sw) * float(dot);
}

// B is a transposed view of contiguous [N,K] weights. Each logical warp
// reduces one dot product in INT32 and applies the two scales just once.
template <typename T>
__global__ void Dense(T* out, const int* a, const float* as, const int* b,
                      const float* bs, const T* bias, size_t rows, size_t cols,
                      size_t words, size_t bias_stride, bool ordered) {
  constexpr auto dev = Device::Type::kIluvatar;
  const int lane = threadIdx.x % 32;
  const size_t i = size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
  if (i >= rows * cols) return;
  const size_t row = i / cols, col = i % cols;
  int sum = 0;
  for (size_t j = lane; j < words; j += 32)
    sum = __dp4a(a[row * words + j], b[col * words + j], sum);
  for (int step = 16; step; step /= 2)
    sum += __shfl_down_sync(0xffffffff, sum, step, 32);
  if (lane == 0) {
    float value = ScaleDot(sum, as[row], bs[col], rows, ordered);
    if (bias)
      value += Caster<dev>::template Cast<float>(bias[row * bias_stride + col]);
    out[i] = Caster<dev>::template Cast<T>(value);
  }
}

#if defined(__IXCC__) && __IVCORE_ARCH_LIST__ == 11
// Each wave owns 64 output channels and one or more 16-row tiles.
// Reuse each checkpoint-order weight fragment across the row tiles.
template <int Tiles>
static __global__ void DenseTile(__nv_bfloat16* out, const int8_t* x,
                                 const float* sx, const int* w, const float* sw,
                                 size_t width, size_t cols, size_t rows) {
  using Vec = int __attribute__((ext_vector_type(4)));
  using Bytes = signed char __attribute__((ext_vector_type(8)));
  const int lane = threadIdx.x % 16, group = threadIdx.x / 16;
  const size_t row = size_t(blockIdx.y) * 16 * Tiles;
  const size_t col = size_t(blockIdx.x) * 64 + lane;
  const auto* a = x + (row + group * 4) * width + lane;
  const auto* b = w + col * (width / 4) + group;
  Vec sum[Tiles][4] = {};
  for (size_t start = 0; start < width; start += 64) {
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const size_t k = start + step * 32;
      Bytes tile[Tiles];
#pragma unroll
      for (int t = 0; t < Tiles; ++t) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const auto* input = a + (t * 16 + j) * width + k;
          tile[t][j] = input[0];
          tile[t][j + 4] = input[16];
        }
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int* ptr = b + (j * 16 * width + k) / 4;
        const int2 v = make_int2(ptr[0], ptr[4]);
#pragma unroll
        for (int t = 0; t < Tiles; ++t)
          sum[t][j] = __ivcorex_matrix_mad_i32x4_i8x8(
              tile[t], __builtin_bit_cast(Bytes, v), sum[t][j]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < Tiles; ++t) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const size_t c = col + j * 16;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const size_t r = row + t * 16 + i * 4 + group;
        out[r * cols + c] =
            __float2bfloat16(ScaleDot(sum[t][j][i], sx[r], sw[c], rows, true));
      }
    }
  }
}
#endif

}  // namespace iluvatar_i8
}  // namespace infini::ops

#if defined(__IXCC__) && __IVCORE_ARCH_LIST__ == 11
#include "native/cuda/iluvatar/ops/i8_gemm/prefill.cuh"
#endif

namespace infini::ops {

template <>
class Operator<I8Gemm, Device::Type::kIluvatar, 0> : public I8Gemm {
 public:
  Operator(Tensor c, Tensor a, Tensor as, Tensor b, Tensor bs,
           std::optional<Tensor> bias)
      : I8Gemm(c, a, as, b, bs, bias) {
#if defined(__IXCC__) && __IVCORE_ARCH_LIST__ == 11
    if (!bias && c.dtype() == DataType::kBFloat16 && c.ndim() == 2 &&
        a.ndim() == 2 && c.size(0) == 2048 && Target(a.size(1), c.size(1)))
      scratch_ = c.numel() * sizeof(int);
#endif
  }

  size_t workspace_size_in_bytes() const override { return scratch_; }

 private:
  size_t scratch_ = 0;
  static bool Target(size_t k, size_t n) {
    return (k == 4096 && n == 768) || (k == 512 && n == 4096);
  }

  bool Ready(Tensor c, Tensor a, Tensor as, Tensor b, Tensor bs) const {
    if (!scratch_ || !workspace_ || workspace_size_in_bytes_ < scratch_ ||
        reinterpret_cast<uintptr_t>(workspace_) % 16)
      return false;
    Tensor work(workspace_, c.shape(), DataType::kInt32, c.device());
    for (auto t : {c, a, as, b, bs}) {
      if (reinterpret_cast<uintptr_t>(t.data()) % 16 ||
          cuda_binary_view::Overlaps(work, scratch_, t,
                                     t.numel() * t.element_size()))
        return false;
    }
    return true;
  }

 public:
  static bool supports(Tensor c, const Tensor a, const Tensor as,
                       const Tensor b, const Tensor bs,
                       const std::optional<Tensor> bias) {
    using namespace cuda_binary_view;
    if (c.device().type() != Device::Type::kIluvatar || c.ndim() != 2 ||
        a.ndim() != 2 || b.ndim() != 2 || !a.IsContiguous() ||
        !c.IsContiguous() || !as.IsContiguous() || !bs.IsContiguous() ||
        a.dtype() != DataType::kInt8 || b.dtype() != DataType::kInt8 ||
        as.dtype() != DataType::kFloat32 || bs.dtype() != DataType::kFloat32 ||
        (c.dtype() != DataType::kFloat16 && c.dtype() != DataType::kBFloat16 &&
         c.dtype() != DataType::kFloat32))
      return false;
    const auto m = c.size(0), n = c.size(1), k = a.size(1);
    if (!m || !n || !k || k % 4 || k > INT_MAX / 16384 || m > INT_MAX / n ||
        a.size(0) != m || b.shape() != Tensor::Shape{k, n} ||
        b.strides() != Tensor::Strides{1, static_cast<ptrdiff_t>(k)} ||
        as.shape() != Tensor::Shape{m, 1} || bs.shape() != Tensor::Shape{n, 1})
      return false;
    size_t bytes = 0;
    int device = -1;
    if (!SpanBytes(c, &bytes) || cudaGetDevice(&device) != cudaSuccess ||
        device != c.device().index() ||
        reinterpret_cast<uintptr_t>(c.data()) % c.element_size())
      return false;
    const auto valid = [&](const Tensor t, size_t alignment) {
      size_t span = 0;
      return t.device() == c.device() && SpanBytes(t, &span) &&
             reinterpret_cast<uintptr_t>(t.data()) % alignment == 0 &&
             !Overlaps(c, bytes, t, span);
    };
    return valid(a, 4) && valid(b, 4) && valid(as, 4) && valid(bs, 4) &&
           (!bias ||
            (bias->dtype() == c.dtype() && bias->shape() == c.shape() &&
             bias->stride(1) == 1 && valid(*bias, c.element_size())));
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor c, const Tensor a, const Tensor as, const Tensor b,
                  const Tensor bs,
                  const std::optional<Tensor> bias) const override {
    if (!supports(c, a, as, b, bs, bias))
      throw std::invalid_argument("unsupported Iluvatar I8Gemm operands");
    auto stream = static_cast<cudaStream_t>(stream_);
    DispatchFunc<
        List<DataType::kFloat16, DataType::kBFloat16, DataType::kFloat32>>(
        {static_cast<int64_t>(c.dtype())},
        [&](auto tag) {
          using T = TypeMapType<Device::Type::kIluvatar, ListGet<0>(tag)>;
          bool ordered = false;
#if defined(__IXCC__) && __IVCORE_ARCH_LIST__ == 11
          if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            const auto m = c.size(0), n = c.size(1), k = a.size(1);
            ordered = !bias && n % 64 == 0 && k % 64 == 0;
            if (ordered && m % 16 == 0 && m / 16 <= 65535) {
              auto launch = [&](auto tiles) {
                constexpr int count = decltype(tiles)::value;
                iluvatar_i8::DenseTile<count>
                    <<<dim3(n / 64, m / (16 * count)), 64, 0, stream>>>(
                        static_cast<T*>(c.data()),
                        static_cast<const int8_t*>(a.data()),
                        static_cast<const float*>(as.data()),
                        static_cast<const int*>(b.data()),
                        static_cast<const float*>(bs.data()), k, n, m);
              };
              if (m == 2048 && Target(k, n)) {
                if (scratch_ == m * n * sizeof(int) && Ready(c, a, as, b, bs)) {
                  thread_local iluvatar_i8::Prefill prefill;
                  if (prefill.Run(c, a, as, b, bs, workspace_, stream)) return;
                }
                launch(std::integral_constant<int, 4>{});
              } else
                launch(std::integral_constant<int, 1>{});
              return;
            }
          }
#endif
          iluvatar_i8::Dense<<<(c.numel() + 7) / 8, 256, 0, stream>>>(
              static_cast<T*>(c.data()), static_cast<const int*>(a.data()),
              static_cast<const float*>(as.data()),
              static_cast<const int*>(b.data()),
              static_cast<const float*>(bs.data()),
              bias ? static_cast<const T*>(bias->data()) : nullptr, c.size(0),
              c.size(1), a.size(1) / 4, bias ? bias->stride(0) : 0, ordered);
        },
        "Iluvatar::I8Gemm");
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(status));
  }
};

}  // namespace infini::ops
