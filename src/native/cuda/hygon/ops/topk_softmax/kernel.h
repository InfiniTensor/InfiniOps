#ifndef INFINI_OPS_HYGON_TOPK_SOFTMAX_KERNEL_H_
#define INFINI_OPS_HYGON_TOPK_SOFTMAX_KERNEL_H_

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/ops/topk_softmax/kernel.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "native/cuda/ops/topk_softmax/kernel.h"

namespace infini::ops {

template <>
class Operator<TopkSoftmax, Device::Type::kHygon, 0>
    : public CudaTopkSoftmax<Runtime<Device::Type::kHygon>> {
 public:
  using CudaTopkSoftmax<Runtime<Device::Type::kHygon>>::CudaTopkSoftmax;
  bool capture_safe() const override { return true; }

  void operator()(const Tensor logits, std::optional<Tensor> bias,
                  std::optional<Tensor> padding, bool renormalize,
                  Tensor weights, Tensor ids, Tensor pairs) const override {
    if (input_dtype_ != DataType::kBFloat16 ||
        index_dtype_ != DataType::kInt32 || bias || padding ||
        num_experts_ > 128 || topk_ > 8 || !num_tokens_) {
      CudaTopkSoftmax::operator()(logits, bias, padding, renormalize, weights,
                                  ids, pairs);
      return;
    }
    ValidateCallMetadata(logits, bias, padding, renormalize, weights, ids,
                         pairs);
    hygon_moe::TopkSmall<<<(num_tokens_ + 3) / 4, 128, 0,
                           static_cast<cudaStream_t>(stream_)>>>(
        static_cast<const __nv_bfloat16*>(logits.data()),
        static_cast<float*>(weights.data()), static_cast<int*>(ids.data()),
        static_cast<int*>(pairs.data()), num_tokens_, num_experts_, topk_,
        renormalize);
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("Hygon top-k softmax launch failed");
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_HYGON_TOPK_SOFTMAX_KERNEL_H_
