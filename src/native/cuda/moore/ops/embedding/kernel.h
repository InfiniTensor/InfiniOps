#ifndef INFINI_OPS_MOORE_EMBEDDING_KERNEL_H_
#define INFINI_OPS_MOORE_EMBEDDING_KERNEL_H_

#include "kernel.cuh"
#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/polyfills.cuh"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/embedding/kernel.h"

namespace infini::ops {

template <>
class Operator<Embedding, Device::Type::kMoore>
    : public CudaEmbedding<Runtime<Device::Type::kMoore>> {
 public:
  bool capture_safe() const override { return !max_norm_.has_value(); }
  using CudaEmbedding<Runtime<Device::Type::kMoore>>::CudaEmbedding;
  void operator()(const Tensor input, const Tensor weight,
                  const std::optional<int64_t> padding_idx,
                  const std::optional<double> max_norm, const double norm_type,
                  const bool scale_grad_by_freq, const bool sparse,
                  Tensor out) const override {
    if (max_norm || !input.IsContiguous() || !out.IsContiguous()) {
      CudaEmbedding<Runtime<Device::Type::kMoore>>::operator()(
          input, weight, padding_idx, max_norm, norm_type, scale_grad_by_freq,
          sparse, out);
      return;
    }
    if (!input.numel()) return;
    DispatchFunc<
        List<DataType::kInt32, DataType::kInt64>,
        List<DataType::kFloat16, DataType::kBFloat16, DataType::kFloat32>>(
        {static_cast<int64_t>(input.dtype()),
         static_cast<int64_t>(weight.dtype())},
        [&](auto tag) {
          using Index = TypeMapType<Device::Type::kMoore, ListGet<0>(tag)>;
          using T = TypeMapType<Device::Type::kMoore, ListGet<1>(tag)>;
          moore_embedding_detail::Gather<<<
              input.numel(), 256, 0, static_cast<musaStream_t>(stream_)>>>(
              static_cast<const Index*>(input.data()),
              static_cast<const T*>(weight.data()), static_cast<T*>(out.data()),
              weight.size(1), weight.size(0), weight.stride(0),
              weight.stride(1));
        },
        "Moore Embedding");
    assert(musaGetLastError() == musaSuccess);
  }
};

}  // namespace infini::ops

#endif
