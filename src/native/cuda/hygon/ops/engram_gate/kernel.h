#pragma once
#include <algorithm>

#include "base/engram_gate.h"
#include "native/cuda/hygon/ops/engram_gate/kernel.cuh"
#include "native/cuda/hygon/runtime_.h"
namespace infini::ops {
template <>
class Operator<EngramGate, Device::Type::kHygon> : public EngramGate {
 public:
  using EngramGate::EngramGate;
  bool capture_safe() const override { return true; }
  void operator()(const Tensor streams, const Tensor kv, const Tensor weight,
                  float eps, Tensor out) const override {
    auto stream = static_cast<cudaStream_t>(stream_);
    if (!out.numel()) return;
    auto rows = streams.size(0) * streams.size(1);
    engram_gate::Gate<256><<<std::min<size_t>(65535, rows), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(streams.data()),
        static_cast<const __nv_bfloat16*>(kv.data()),
        static_cast<const float*>(weight.data()), eps,
        static_cast<__nv_bfloat16*>(out.data()), rows, streams.size(1),
        streams.size(2));
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("EngramGate launch failed");
  }
};
}  // namespace infini::ops
