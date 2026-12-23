#ifndef INFINI_OPS_HYGON_TOPK_SOFTMAX_KERNEL_H_
#define INFINI_OPS_HYGON_TOPK_SOFTMAX_KERNEL_H_

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/ops/topk_softmax/wave_topk.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "native/cuda/ops/topk_softmax/kernel.h"

namespace infini::ops {

template <>
class Operator<TopkSoftmax, Device::Type::kHygon, 0>
    : public CudaTopkSoftmax<Runtime<Device::Type::kHygon>> {
 public:
  using CudaTopkSoftmax<Runtime<Device::Type::kHygon>>::CudaTopkSoftmax;
  void operator()(const Tensor gating, std::optional<Tensor> bias,
                  std::optional<Tensor> padding, bool renormalize,
                  Tensor weights, Tensor indices,
                  Tensor sources) const override {
    if (bias || padding || num_experts_ != 128 || topk_ > 8) {
      CudaTopkSoftmax::operator()(gating, bias, padding, renormalize, weights,
                                  indices, sources);
      return;
    }
    ValidateCallMetadata(gating, bias, padding, renormalize, weights, indices,
                         sources);
    if (num_tokens_ == 0) return;
    using InputTypes = ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>;
    using IndexTypes =
        List<DataType::kInt32, DataType::kUInt32, DataType::kInt64>;
    auto stream = static_cast<cudaStream_t>(stream_);
    DispatchFunc<InputTypes, IndexTypes>(
        {static_cast<int64_t>(input_dtype_),
         static_cast<int64_t>(index_dtype_)},
        [&](auto list_tag) {
          using Input = TypeMapType<Device::Type::kHygon, ListGet<0>(list_tag)>;
          using Index = TypeMapType<Device::Type::kHygon, ListGet<1>(list_tag)>;
          topk_softmax_detail::HygonWaveTopkSoftmax<Input, Index>
              <<<static_cast<unsigned int>(num_tokens_), 64, 0, stream>>>(
                  static_cast<const Input*>(gating.data()),
                  static_cast<float*>(weights.data()),
                  static_cast<Index*>(indices.data()),
                  static_cast<int32_t*>(sources.data()), num_tokens_, topk_,
                  renormalize_);
        },
        "Hygon top-k softmax");
  }
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_HYGON_TOPK_SOFTMAX_KERNEL_H_
