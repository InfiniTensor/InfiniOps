#ifndef INFINI_OPS_CUDA_GROUPED_RMS_NORM_KERNEL_H_
#define INFINI_OPS_CUDA_GROUPED_RMS_NORM_KERNEL_H_

#include <cstddef>

#include "base/grouped_rms_norm.h"
#include "common/contract.h"
#include "common/generic_utils.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/grouped_rms_norm/kernel.cuh"
#include "native/cuda/runtime_utils.h"
namespace infini::ops {

template <typename Backend>
class CudaGroupedRmsNorm : public GroupedRmsNorm {
 public:
  CudaGroupedRmsNorm(const Tensor input, const Tensor weight, double eps,
                     size_t group_size, Tensor out)
      : GroupedRmsNorm{input, weight, eps, group_size, out}, block_size_{256} {
    // For contiguous tensors, we can launch one block per group.
    if (is_input_contiguous_ && is_out_contiguous_) {
      return;
    }
    // Non-contiguous tensors are not supported in the first version.
    INFINI_OPS_INVALID(
        "GroupedRmsNorm currently supports contiguous tensors only");
  }

  void operator()(const Tensor input, const Tensor weight, double eps,
                  size_t group_size, Tensor out) const override {
    if (output_size_ == 0) return;

    const size_t num_groups = output_size_ / group_size_;
    if (num_groups == 0) return;

    DispatchFunc<AllFloatTypes, AllCudaBlockSizes>(
        {static_cast<int64_t>(out_type_), block_size_}, [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kBlockSize = ListGet<1>(list_tag);

          auto cuda_stream =
              static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
          dim3 blockDims(kBlockSize);
          dim3 gridDims(static_cast<unsigned int>(
              std::min(num_groups, static_cast<size_t>(65535))));
          // For large tensors, use 2D grid.
          if (num_groups > 65535) {
            size_t y = (num_groups + 65534) / 65535;
            gridDims = dim3(65535, static_cast<unsigned int>(y));
          }

          T* d_out = reinterpret_cast<T*>(out.data());
          const T* d_input = reinterpret_cast<const T*>(input.data());
          const T* d_weight = reinterpret_cast<const T*>(weight.data());

          GroupedRmsNormKernel<T, kBlockSize>
              <<<gridDims, blockDims, 0, cuda_stream>>>(
                  d_out, d_input, d_weight, output_size_, normalized_size_,
                  group_size_, static_cast<float>(eps_));
        });
  }

 protected:
  int block_size_{256};
};

}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_GROUPED_RMS_NORM_KERNEL_H_
