#ifndef INFINI_OPS_CUDA_HC_COMBINE_WEIGHTED_RMS_NORM_KERNEL_H_
#define INFINI_OPS_CUDA_HC_COMBINE_WEIGHTED_RMS_NORM_KERNEL_H_

#include <cstddef>

#include "base/hc_combine_weighted_rms_norm.h"
#include "common/generic_utils.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/hc_combine_weighted_rms_norm/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaHcCombineWeightedRmsNorm : public HcCombineWeightedRmsNorm {
 public:
  using HcCombineWeightedRmsNorm::HcCombineWeightedRmsNorm;

  void operator()(const Tensor hyper_input, const Tensor block_output,
                  const Tensor injection_weight, const Tensor weight,
                  size_t hidden_size, size_t hc_count, double eps,
                  Tensor combined, Tensor normed) const override {
    const size_t num_groups = num_rows_ * hc_count_;
    if (num_groups == 0) return;

    DispatchFunc<AllFloatTypes>(
        {static_cast<int64_t>(dtype_)},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          auto cuda_stream =
              static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
          dim3 blockDims(256);
          dim3 gridDims(static_cast<unsigned int>(
              std::min(num_groups, static_cast<size_t>(65535))));
          if (num_groups > 65535) {
            const size_t y = (num_groups + 65534) / 65535;
            gridDims = dim3(65535, static_cast<unsigned int>(y));
          }
          if constexpr (sizeof(T) == 2) {
            const auto aligned = [](const Tensor& x) {
              return reinterpret_cast<uintptr_t>(x.data()) % alignof(uint2) ==
                     0;
            };
            if (aligned(hyper_input) && aligned(block_output) &&
                aligned(weight) && aligned(combined) && aligned(normed)) {
              const bool vec512 = hidden_size_ == 512 * 4 * 1;
              const bool vec512x2 = hidden_size_ == 512 * 4 * 2;
              const bool vec256 = hidden_size_ == 256 * 4 * 1;
              if (vec512) {
                HcCombineWeightedRmsNormKernel<T, 512, 4, 1>
                    <<<gridDims, 512, 0, cuda_stream>>>(
                        reinterpret_cast<T*>(combined.data()),
                        reinterpret_cast<T*>(normed.data()),
                        reinterpret_cast<const T*>(hyper_input.data()),
                        reinterpret_cast<const T*>(block_output.data()),
                        reinterpret_cast<const T*>(injection_weight.data()),
                        reinterpret_cast<const T*>(weight.data()), num_rows_,
                        hidden_size_, hc_count_, static_cast<float>(eps_));
                return;
              }
              if (vec512x2) {
                HcCombineWeightedRmsNormKernel<T, 512, 4, 2>
                    <<<gridDims, 512, 0, cuda_stream>>>(
                        reinterpret_cast<T*>(combined.data()),
                        reinterpret_cast<T*>(normed.data()),
                        reinterpret_cast<const T*>(hyper_input.data()),
                        reinterpret_cast<const T*>(block_output.data()),
                        reinterpret_cast<const T*>(injection_weight.data()),
                        reinterpret_cast<const T*>(weight.data()), num_rows_,
                        hidden_size_, hc_count_, static_cast<float>(eps_));
                return;
              }
              if (vec256) {
                HcCombineWeightedRmsNormKernel<T, 256, 4, 1>
                    <<<gridDims, 256, 0, cuda_stream>>>(
                        reinterpret_cast<T*>(combined.data()),
                        reinterpret_cast<T*>(normed.data()),
                        reinterpret_cast<const T*>(hyper_input.data()),
                        reinterpret_cast<const T*>(block_output.data()),
                        reinterpret_cast<const T*>(injection_weight.data()),
                        reinterpret_cast<const T*>(weight.data()), num_rows_,
                        hidden_size_, hc_count_, static_cast<float>(eps_));
                return;
              }
            }
          }
          HcCombineWeightedRmsNormScalarKernel<T, 256>
              <<<gridDims, blockDims, 0, cuda_stream>>>(
                  reinterpret_cast<T*>(combined.data()),
                  reinterpret_cast<T*>(normed.data()),
                  reinterpret_cast<const T*>(hyper_input.data()),
                  reinterpret_cast<const T*>(block_output.data()),
                  reinterpret_cast<const T*>(injection_weight.data()),
                  reinterpret_cast<const T*>(weight.data()), num_rows_,
                  hidden_size_, hc_count_, static_cast<float>(eps_));
        },
        "CudaHcCombineWeightedRmsNorm::operator()");
  }
};

}  // namespace infini::ops
#endif
