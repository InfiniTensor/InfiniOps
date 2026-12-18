#pragma once
#include "base/ragged_block_topk.h"
#include "native/cuda/hygon/ops/ragged_block_topk/kernel.cuh"
#include "native/cuda/hygon/runtime_.h"
namespace infini::ops {
template <>
class Operator<RaggedBlockTopk, Device::Type::kHygon> : public RaggedBlockTopk {
 public:
  using RaggedBlockTopk::RaggedBlockTopk;
  bool capture_safe() const override { return true; }
  void operator()(const Tensor scores, const Tensor lengths,
                  std::optional<Tensor> blocks, int64_t block_size,
                  bool select_blocks, Tensor out) const override {
    if (!out.numel()) return;
    auto stream = static_cast<cudaStream_t>(stream_);
    ragged_topk::Select<<<scores.size(0), ragged_topk::kThreads, 0, stream>>>(
        static_cast<const float*>(scores.data()),
        static_cast<const int*>(lengths.data()),
        blocks ? static_cast<const int*>(blocks->data()) : nullptr, block_size,
        select_blocks, static_cast<int*>(out.data()), scores.size(1),
        out.size(1));
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("RaggedBlockTopk launch failed");
  }
};
}  // namespace infini::ops
