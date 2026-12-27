#pragma once

#include <algorithm>
#include <climits>
#include <stdexcept>

#include "dispatcher.h"
#include "native/cuda/iluvatar/caster.cuh"
#include "native/cuda/iluvatar/quantize_w8a8.cuh"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/ops/per_channel_quant_i8/kernel.cuh"
#include "native/cuda/ops/per_channel_quant_i8/kernel.h"

namespace infini::ops {

template <>
class Operator<PerChannelQuantI8, Device::Type::kIluvatar, 0>
    : public CudaPerChannelQuantI8<Runtime<Device::Type::kIluvatar>> {
  using Base = CudaPerChannelQuantI8<Runtime<Device::Type::kIluvatar>>;
  const bool dynamic_bf16_;

  static bool valid(bool dynamic, Tensor x, Tensor packed, Tensor scale) {
    // The shared W8A8 kernel uses int offsets with a 256-element step.
    return Base::supports(x, packed, scale) &&
           (!dynamic ||
            (x.dtype() == DataType::kBFloat16 && x.numel() <= INT_MAX - 256));
  }

 public:
  Operator(const Config& config, Tensor x, Tensor packed, Tensor scale)
      : Base(x, packed, scale),
        dynamic_bf16_(PerChannelQuantI8Config::DynamicBf16From(config)) {}

  static bool supports(const Config& config, Tensor x, Tensor packed,
                       Tensor scale) {
    const bool dynamic = PerChannelQuantI8Config::DynamicBf16From(config);
    return (dynamic || !config.requires_config_aware_provider()) &&
           valid(dynamic, x, packed, scale);
  }

  void operator()(const Tensor x, Tensor packed, Tensor scale) const override {
    if (!valid(dynamic_bf16_, x, packed, scale))
      throw std::invalid_argument("unsupported per-channel INT8 operands");
    const auto rows = x.shape()[0];
    if (!rows) return;
    const auto blocks = static_cast<unsigned>(std::min<size_t>(rows, 65535));
    const auto stream = static_cast<cudaStream_t>(stream_);
    if (dynamic_bf16_) {
      iluvatar_i8::Quantize<false><<<rows, 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(x.data()),
          static_cast<std::int8_t*>(packed.data()),
          static_cast<float*>(scale.data()), x.size(1));
    } else {
      DispatchFunc<
          List<DataType::kFloat16, DataType::kBFloat16, DataType::kFloat32>>(
          {static_cast<int64_t>(x.dtype())},
          [&](auto tag) {
            using T = TypeMapType<Device::Type::kIluvatar, ListGet<0>(tag)>;
            per_channel_i8_detail::Kernel<<<blocks, 256, 0, stream>>>(
                static_cast<const T*>(x.data()),
                static_cast<std::int8_t*>(packed.data()),
                static_cast<float*>(scale.data()), rows, x.shape()[1]);
          },
          "Iluvatar::PerChannelQuantI8");
    }
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(status));
  }
};

}  // namespace infini::ops
