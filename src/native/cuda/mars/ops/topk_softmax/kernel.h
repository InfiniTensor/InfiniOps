#ifndef INFINI_OPS_MARS_TOPK_SOFTMAX_KERNEL_H_
#define INFINI_OPS_MARS_TOPK_SOFTMAX_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/ops/topk_softmax/router.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/topk_softmax/kernel.h"
namespace infini::ops {

template <>
class Operator<TopkSoftmax, Device::Type::kMars, 0>
    : public CudaTopkSoftmax<Runtime<Device::Type::kMars>> {
 public:
  using CudaTopkSoftmax<Runtime<Device::Type::kMars>>::CudaTopkSoftmax;
  bool capture_safe() const override { return true; }
  void operator()(const Tensor x, std::optional<Tensor> bias,
                  std::optional<Tensor> padding, const bool normalize,
                  Tensor weights, Tensor indices,
                  Tensor scratch) const override {
    if (num_experts_ != 128 || topk_ != 8 || !num_tokens_ || bias || padding ||
        input_dtype_ != DataType::kBFloat16 ||
        index_dtype_ != DataType::kInt32 || softcap_ != 0 || min_sum_ != 0) {
      return CudaTopkSoftmax<Runtime<Device::Type::kMars>>::operator()(
          x, bias, padding, normalize, weights, indices, scratch);
    }
    ValidateCallMetadata(x, bias, padding, normalize, weights, indices,
                         scratch);
    if (num_tokens_ <= 128) {
      Rank128<<<num_tokens_, 512, 0, static_cast<hcStream_t>(stream_)>>>(
          static_cast<const __hpcc_bfloat16*>(x.data()),
          static_cast<float*>(weights.data()),
          static_cast<int*>(indices.data()), static_cast<int*>(scratch.data()),
          num_tokens_, normalize);
      return;
    }
    Router128<<<num_tokens_, 32, 0, static_cast<hcStream_t>(stream_)>>>(
        static_cast<const __hpcc_bfloat16*>(x.data()),
        static_cast<float*>(weights.data()), static_cast<int*>(indices.data()),
        static_cast<int*>(scratch.data()), num_tokens_, normalize);
  }
};

}  // namespace infini::ops

#endif
