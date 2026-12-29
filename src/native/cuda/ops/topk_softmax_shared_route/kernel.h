#ifndef INFINI_OPS_CUDA_TOPK_SOFTMAX_SHARED_ROUTE_KERNEL_H_
#define INFINI_OPS_CUDA_TOPK_SOFTMAX_SHARED_ROUTE_KERNEL_H_

#include <cstdint>

#include "base/topk_softmax_shared_route.h"
#include "common/contract.h"
#include "common/generic_utils.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/topk_softmax/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaTopkSoftmaxSharedRoute : public TopkSoftmaxSharedRoute {
 public:
  using TopkSoftmaxSharedRoute::TopkSoftmaxSharedRoute;

  void operator()(const Tensor gating_output, std::optional<Tensor> bias,
                  std::optional<Tensor> is_padding, const Tensor shared_logits,
                  bool renormalize, int64_t shared_expert, Tensor topk_weights,
                  Tensor topk_indices,
                  Tensor token_expert_indices) const override {
    if (tokens_ == 0) return;
    auto stream = static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    const float softcap = TopkSoftmaxConfig::SoftcapFrom(*config_ptr_);
    const float min_sum = TopkSoftmaxConfig::MinSumFrom(*config_ptr_);
    using InputTypes = ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>;
    DispatchFunc<InputTypes, List<DataType::kInt32>>(
        {static_cast<int64_t>(gating_output.dtype()),
         static_cast<int64_t>(topk_indices.dtype())},
        [&](auto list_tag) {
          using Input = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          using Index = TypeMapType<Backend::kDeviceType, ListGet<1>(list_tag)>;
          topk_softmax_detail::TopkSoftmaxWarpKernel<Backend::kDeviceType,
                                                     Input, Index>
              <<<static_cast<unsigned int>(tokens_), 32, 0, stream>>>(
                  reinterpret_cast<const Input*>(gating_output.data()),
                  bias ? reinterpret_cast<const float*>(bias->data()) : nullptr,
                  is_padding
                      ? reinterpret_cast<const uint8_t*>(is_padding->data())
                      : nullptr,
                  reinterpret_cast<float*>(topk_weights.data()),
                  reinterpret_cast<Index*>(topk_indices.data()),
                  reinterpret_cast<int32_t*>(token_expert_indices.data()),
                  static_cast<int32_t>(tokens_),
                  static_cast<int32_t>(num_experts_),
                  static_cast<int32_t>(topk_), renormalize_, softcap, min_sum,
                  shared_logits.data(), static_cast<int64_t>(shared_stride_),
                  static_cast<int32_t>(shared_expert_),
                  static_cast<int32_t>(topk_ + 1), gating_output.stride(0));
        },
        "CudaTopkSoftmaxSharedRoute::operator()");
    if (cudaGetLastError() != cudaSuccess) {
      INFINI_OPS_INVALID("TopkSoftmaxSharedRoute CUDA launch failed");
    }
  }
};

}  // namespace infini::ops
#endif
