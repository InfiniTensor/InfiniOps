#pragma once
#include <algorithm>

#include "base/mxfp8_embedding.h"
#include "native/cuda/hygon/ops/mxfp8_embedding/kernel.cuh"
#include "native/cuda/hygon/runtime_.h"
namespace infini::ops {
template <>
class Operator<Mxfp8Embedding, Device::Type::kHygon> : public Mxfp8Embedding {
 public:
  using Mxfp8Embedding::Mxfp8Embedding;
  bool capture_safe() const override { return true; }
  void operator()(const Tensor ids, const Tensor table, const Tensor scales,
                  int64_t first, Tensor out) const override {
    auto stream = static_cast<cudaStream_t>(stream_);
    if (!out.numel()) return;
    mxfp8_embedding::Lookup<<<
        std::min<size_t>(65535, 1 + (out.numel() - 1) / 256), 256, 0, stream>>>(
        static_cast<const int64_t*>(ids.data()),
        static_cast<const uint8_t*>(table.data()),
        static_cast<const uint8_t*>(scales.data()), first, table.size(0),
        table.size(1), out.numel(), static_cast<__nv_bfloat16*>(out.data()));
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("Mxfp8Embedding launch failed");
  }
};
}  // namespace infini::ops
