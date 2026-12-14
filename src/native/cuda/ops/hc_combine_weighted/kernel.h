#ifndef INFINI_OPS_CUDA_HC_COMBINE_WEIGHTED_KERNEL_H_
#define INFINI_OPS_CUDA_HC_COMBINE_WEIGHTED_KERNEL_H_

#include <cstddef>

#include "base/hc_combine_weighted.h"
#include "common/generic_utils.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/hc_combine_weighted/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaHcCombineWeighted : public HcCombineWeighted {
 public:
  CudaHcCombineWeighted(const Tensor hyper_input, const Tensor block_output,
                        const Tensor injection_weight, Tensor out,
                        size_t hidden_size, size_t hc_count)
      : HcCombineWeighted{hyper_input, block_output, injection_weight,
                          out,         hidden_size,  hc_count} {}

  void operator()(const Tensor hyper_input, const Tensor block_output,
                  const Tensor injection_weight, Tensor out, size_t hidden_size,
                  size_t hc_count) const override {
    const size_t total = num_rows_ * hc_hidden_size_;
    if (total == 0) return;

    int block_size = RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();
    DispatchFunc<AllFloatTypes, AllCudaBlockSizes>(
        {static_cast<int64_t>(dtype_), block_size}, [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kBlockSize = ListGet<1>(list_tag);
          auto cuda_stream =
              static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
          dim3 blockDims(kBlockSize);
          dim3 gridDims(
              static_cast<unsigned int>((total + kBlockSize - 1) / kBlockSize));
          HcCombineWeightedKernel<T, kBlockSize>
              <<<gridDims, blockDims, 0, cuda_stream>>>(
                  reinterpret_cast<T*>(out.data()),
                  reinterpret_cast<const T*>(hyper_input.data()),
                  reinterpret_cast<const T*>(block_output.data()),
                  reinterpret_cast<const T*>(injection_weight.data()),
                  num_rows_, hidden_size_, hc_count_);
        });
  }
};

}  // namespace infini::ops
#endif
