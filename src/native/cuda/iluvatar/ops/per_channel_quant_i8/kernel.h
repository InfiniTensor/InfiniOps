#pragma once
#include "base/per_channel_quant_i8.h"
#include "native/cuda/iluvatar/v4_quant.cuh"

namespace infini::ops {

template <>
class Operator<PerChannelQuantI8, Device::Type::kIluvatar>
    : public PerChannelQuantI8 {
 public:
  using PerChannelQuantI8::PerChannelQuantI8;
  bool capture_safe() const override { return true; }
  static bool supports(Tensor x, Tensor packed, Tensor scale) {
    return x.device().type() == Device::Type::kIluvatar &&
           packed.device() == x.device() && scale.device() == x.device() &&
           x.ndim() == 2 && x.size(1) > 0 &&
           (x.dtype() == DataType::kBFloat16 ||
            x.dtype() == DataType::kFloat32 ||
            x.dtype() == DataType::kFloat16) &&
           packed.dtype() == DataType::kInt8 &&
           scale.dtype() == DataType::kFloat32 && packed.shape() == x.shape() &&
           scale.shape() == Tensor::Shape{x.size(0), 1} && x.IsContiguous() &&
           packed.IsContiguous() && scale.IsContiguous();
  }
  void operator()(Tensor x, Tensor packed, Tensor scale) const override {
    if (!supports(x, packed, scale))
      throw std::invalid_argument("Unsupported Iluvatar INT8 quantization");
    if (!x.size(0)) return;
    using namespace iluvatar_dynamic_int8;
    auto launch = [&](auto tag) {
      using T = decltype(tag);
      iluvatar_dynamic_int8::Quantize<T, true>
          <<<std::min<size_t>(65535, x.size(0)), 128, 0,
             static_cast<cudaStream_t>(stream_)>>>(
              static_cast<const T*>(x.data()),
              static_cast<int8_t*>(packed.data()),
              static_cast<float*>(scale.data()), x.size(0), x.size(1));
    };
    if (x.dtype() == DataType::kBFloat16 && x.size(0) <= 65535 &&
        !(reinterpret_cast<uintptr_t>(x.data()) % 16) &&
        !(reinterpret_cast<uintptr_t>(packed.data()) % 8) &&
        (x.size(1) == 4096 || x.size(1) == 1024 || x.size(1) == 512)) {
      const auto in = static_cast<const __nv_bfloat16*>(x.data());
      auto out = static_cast<int8_t*>(packed.data());
      auto scales = static_cast<float*>(scale.data());
      auto stream = static_cast<cudaStream_t>(stream_);
      if (x.size(1) == 4096)
        QuantizeRow<4096, true><<<x.size(0), 512, 0, stream>>>(in, out, scales);
      else if (x.size(1) == 1024)
        QuantizeRow<1024, true><<<x.size(0), 128, 0, stream>>>(in, out, scales);
      else
        QuantizeRow<512, true><<<x.size(0), 64, 0, stream>>>(in, out, scales);
    } else if (x.dtype() == DataType::kFloat32)
      launch(float{});
    else if (x.dtype() == DataType::kBFloat16)
      launch(__nv_bfloat16{});
    else
      launch(__half{});
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("Iluvatar dynamic quantization failed");
  }
};
}  // namespace infini::ops
