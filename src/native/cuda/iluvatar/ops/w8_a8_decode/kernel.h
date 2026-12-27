#pragma once

#include "base/w8_a8_decode.h"
#include "native/cuda/iluvatar/ops/i8_gemm/kernel.h"
#include "native/cuda/iluvatar/quantize_w8a8.cuh"

namespace infini::ops {
namespace iluvatar_i8 {

// One CTA shares its quantized input between eight output channels.
// Each lane uses the same DP4A order as Dense, with no global temporary.
template <int K>
__global__ void Decode(__nv_bfloat16* out, const __nv_bfloat16* x,
                       const int* weight, const float* scale) {
  __shared__ int q[K / 4];
  __shared__ float sx;
  QuantizeRow<false, K>(x, reinterpret_cast<int8_t*>(q), &sx, K, 0);
  __syncthreads();

  const int lane = threadIdx.x % 32;
  const int col = blockIdx.x * 8 + threadIdx.x / 32;
  const int* w = weight + col * (K / 4);
  int sum = 0;
#pragma unroll 4
  for (int j = lane; j < K / 4; j += 32) sum = __dp4a(q[j], w[j], sum);
  for (int step = 16; step; step /= 2)
    sum += __shfl_down_sync(0xffffffff, sum, step, 32);
  if (!lane)
    out[col] = __float2bfloat16(ScaleDot(sum, sx, scale[col], 1, true));
}

}  // namespace iluvatar_i8

template <>
class Operator<W8A8Decode, Device::Type::kIluvatar> : public W8A8Decode {
 public:
  using W8A8Decode::W8A8Decode;

  static bool supports(Tensor out, Tensor x, Tensor w, Tensor scale) {
    // I8Gemm uses weight-first scaling only on IVCore11.
#if !defined(__IXCC__) || __IVCORE_ARCH_LIST__ != 11
    return false;
#endif
    if (out.ndim() != 2 || x.ndim() != 2 || out.size(0) != 1 ||
        x.size(0) != 1 || out.device().type() != Device::Type::kIluvatar ||
        out.dtype() != DataType::kBFloat16 || x.dtype() != out.dtype() ||
        w.dtype() != DataType::kInt8 || scale.dtype() != DataType::kFloat32)
      return false;
    const auto n = out.size(1), k = x.size(1);
    if (!((k == 4096 && n == 768) || (k == 512 && n == 4096)) ||
        w.shape() != Tensor::Shape{n, k} ||
        scale.shape() != Tensor::Shape{n, 1})
      return false;
    const auto valid = [&](Tensor t, size_t align) {
      return t.device() == out.device() && t.IsContiguous() && t.data() &&
             reinterpret_cast<uintptr_t>(t.data()) % align == 0 &&
             !cuda_binary_view::Overlaps(out, 2 * n, t,
                                         t.numel() * t.element_size());
    };
    int device = -1;
    return out.IsContiguous() && out.data() &&
           reinterpret_cast<uintptr_t>(out.data()) % 2 == 0 && valid(x, 2) &&
           valid(w, 4) && valid(scale, 4) &&
           cudaGetDevice(&device) == cudaSuccess &&
           device == out.device().index();
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor out, Tensor x, Tensor w, Tensor scale) const override {
    if (!supports(out, x, w, scale))
      throw std::invalid_argument("unsupported Iluvatar W8A8 decode operands");
    auto launch = [&](auto k) {
      iluvatar_i8::Decode<decltype(k)::value>
          <<<out.size(1) / 8, 256, 0, static_cast<cudaStream_t>(stream_)>>>(
              static_cast<__nv_bfloat16*>(out.data()),
              static_cast<const __nv_bfloat16*>(x.data()),
              static_cast<const int*>(w.data()),
              static_cast<const float*>(scale.data()));
    };
    if (x.size(1) == 4096)
      launch(std::integral_constant<int, 4096>{});
    else
      launch(std::integral_constant<int, 512>{});
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(status));
  }
};

}  // namespace infini::ops
