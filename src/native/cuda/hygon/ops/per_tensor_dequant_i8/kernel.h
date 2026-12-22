#pragma once

#include "base/per_tensor_dequant_i8.h"
#include "native/cuda/hygon/per_tensor_i8.cuh"

namespace infini::ops {
namespace hygon_tensor_i8 {
template <class T, int V>
struct alignas(sizeof(T) * V) OutputPack {
  T values[V];
};
template <class T, int V>
__global__ void DequantPacked(T* y, const int8_t* x, const float* scale,
                              const float* zero, size_t count) {
  const size_t first = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * V;
  if (first >= count) return;
  const float s = scale[0];
  const float z = zero ? zero[0] : 0.f;
  OutputPack<T, V> output;
#pragma unroll
  for (int part = 0; part < V / 4; ++part) {
    const unsigned bits = reinterpret_cast<const unsigned*>(x + first)[part];
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
      float q = float(static_cast<int8_t>((bits >> (8 * lane)) & 255));
      if (zero) q = q - z;
      float value;
      asm("v_mul_f32 %0, %1, %2" : "=v"(value) : "v"(q), "v"(s));
      output.values[part * 4 + lane] = Convert::template Cast<T>(value);
    }
  }
  *reinterpret_cast<OutputPack<T, V>*>(y + first) = output;
}
}  // namespace hygon_tensor_i8

template <>
class Operator<PerTensorDequantI8, Device::Type::kHygon>
    : public PerTensorDequantI8 {
 public:
  using PerTensorDequantI8::PerTensorDequantI8;
  bool capture_safe() const override { return true; }

  static bool supports(Tensor x, Tensor packed, Tensor scale,
                       std::optional<Tensor> zero) {
    using namespace hygon_tensor_i8;
    return x.device().type() == Device::Type::kHygon && IsFloat(x) &&
           packed.dtype() == DataType::kInt8 && packed.device() == x.device() &&
           packed.shape() == x.shape() && ScalarOnDevice(scale, x) &&
           (!zero || ScalarOnDevice(*zero, x)) && ValidLayout(x, true) &&
           ValidLayout(packed, false);
  }

  void operator()(Tensor x, Tensor packed, Tensor scale,
                  std::optional<Tensor> zero) const override {
    using namespace hygon_tensor_i8;
    if (!supports(x, packed, scale, zero))
      throw std::invalid_argument(
          "Unsupported Hygon per-tensor INT8 dequantization");
    const auto count = x.numel();
    if (!count) return;
    const auto stream = static_cast<cudaStream_t>(stream_);
    const unsigned blocks = static_cast<unsigned>(
        std::min<size_t>((count - 1) / kThreads + 1, 65535));
    const auto in_layout = MakeLayout(packed), out_layout = MakeLayout(x);
    auto launch = [&](auto tag) {
      using T = decltype(tag);
      constexpr size_t width = sizeof(T) == 4 ? 4 : 8;
      const size_t packed_blocks = (count - 1) / (kThreads * width) + 1;
      if (count >= 1048576 && in_layout.contiguous && out_layout.contiguous &&
          count % width == 0 && packed_blocks <= 65535 &&
          reinterpret_cast<uintptr_t>(packed.data()) % 4 == 0 &&
          reinterpret_cast<uintptr_t>(x.data()) % (sizeof(T) * width) == 0) {
        DequantPacked<T, width>
            <<<static_cast<unsigned>(packed_blocks), kThreads, 0, stream>>>(
                static_cast<T*>(x.data()),
                static_cast<const int8_t*>(packed.data()),
                static_cast<const float*>(scale.data()),
                zero ? static_cast<const float*>(zero->data()) : nullptr,
                count);
        return;
      }
      Dequantize<T><<<blocks, kThreads, 0, stream>>>(
          static_cast<T*>(x.data()), static_cast<const int8_t*>(packed.data()),
          static_cast<const float*>(scale.data()),
          zero ? static_cast<const float*>(zero->data()) : nullptr, count,
          out_layout, in_layout);
    };
    if (x.dtype() == DataType::kFloat32)
      launch(float{});
    else if (x.dtype() == DataType::kFloat16)
      launch(__half{});
    else
      launch(__nv_bfloat16{});
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("Hygon per-tensor dequantization launch failed");
  }
};

}  // namespace infini::ops
