#ifndef INFINI_OPS_CUDA_RMS_NORM_GATE_MUL_KERNEL_H_
#define INFINI_OPS_CUDA_RMS_NORM_GATE_MUL_KERNEL_H_

#include <cassert>
#include <cstdint>

#include "base/rms_norm_gate_mul.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/rms_norm_gate_mul/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend, bool use_single_row_128 = false>
class CudaRmsNormGateMul : public RmsNormGateMul {
 public:
  using RmsNormGateMul::RmsNormGateMul;

  void operator()(const Tensor input, const Tensor weight, const Tensor gate,
                  float eps, bool sigmoid_gate, Tensor out) const override {
    if (input.numel() == 0) return;
    assert(input.IsContiguous() && out.IsContiguous());
    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    const uint32_t rows = static_cast<uint32_t>(input.size(0));
    const int block_size =
        use_single_row_128 && input.size(1) == 128
            ? 128
            : RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();

    DispatchFunc<ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>,
                 ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>,
                 AllCudaBlockSizes>(
        {static_cast<int64_t>(out.dtype()),
         static_cast<int64_t>(weight.dtype()), block_size},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          using TWeight =
              TypeMapType<Backend::kDeviceType, ListGet<1>(list_tag)>;
          constexpr int kBlockSize = ListGet<2>(list_tag);

          RmsNormGateMulKernel<kBlockSize, Backend::kDeviceType, T, TWeight>
              <<<rows, kBlockSize, 0, cuda_stream>>>(
                  reinterpret_cast<T*>(out.data()),
                  reinterpret_cast<const T*>(input.data()),
                  reinterpret_cast<const TWeight*>(weight.data()),
                  reinterpret_cast<const T*>(gate.data()), input.size(1), eps,
                  sigmoid_gate, gate_group_stride_, gate_head_stride_, heads_,
                  weight.stride(0));
        },
        "CudaRmsNormGateMul::operator()");
  }
};

}  // namespace infini::ops
#endif
