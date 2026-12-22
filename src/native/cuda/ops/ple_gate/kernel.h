#ifndef INFINI_OPS_CUDA_PLE_GATE_KERNEL_H_
#define INFINI_OPS_CUDA_PLE_GATE_KERNEL_H_

#include "base/ple_gate.h"
#include "common/generic_utils.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/ple_gate/kernel.cuh"

namespace infini::ops {

template <typename Backend>
class CudaPleGate : public PleGate {
 public:
  using PleGate::PleGate;

  void operator()(const Tensor key, const Tensor value, const Tensor hidden,
                  const Tensor norm_key_w, const Tensor norm_query_w,
                  const Tensor norm_conv_w, float eps, Tensor gated,
                  Tensor normed) const override {
    if (hidden.size(0) == 0) return;
    constexpr int kBlockSize = 256;
    const auto width = value.size(1);
    const auto hidden_width = hidden.size(1);
    const dim3 grid(static_cast<unsigned>(hidden.size(0)),
                    static_cast<unsigned>(hidden_width / width));
    auto stream = static_cast<typename Backend::Stream>(stream_);
    DispatchFunc<List<DataType::kFloat16, DataType::kBFloat16>>(
        {static_cast<int64_t>(hidden.dtype())}, [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          PleGateKernel<T, kBlockSize><<<grid, kBlockSize, 0, stream>>>(
              reinterpret_cast<const T*>(key.data()),
              reinterpret_cast<const T*>(value.data()),
              reinterpret_cast<const T*>(hidden.data()),
              reinterpret_cast<const T*>(norm_key_w.data()),
              reinterpret_cast<const T*>(norm_query_w.data()),
              reinterpret_cast<const T*>(norm_conv_w.data()), eps,
              reinterpret_cast<T*>(gated.data()),
              reinterpret_cast<T*>(normed.data()), width, hidden_width,
              key.stride(0), value.stride(0));
        });
  }
};

}  // namespace infini::ops
#endif
