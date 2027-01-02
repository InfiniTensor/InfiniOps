#ifndef INFINI_OPS_CUDA_FUSED_ADD_RMS_NORM_KERNEL_H_
#define INFINI_OPS_CUDA_FUSED_ADD_RMS_NORM_KERNEL_H_

#include <cassert>
#include <cstdint>
#include <optional>

#include "base/fused_add_rms_norm.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/fused_add_rms_norm/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaFusedAddRmsNorm : public FusedAddRmsNorm {
 public:
  using FusedAddRmsNorm::FusedAddRmsNorm;

  bool capture_safe() const override { return true; }

  void operator()(Tensor input, Tensor residual,
                  const std::optional<Tensor> weight, float) const override {
    if (num_tokens_ == 0) {
      return;
    }
    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);

    int block_size = RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();

    DispatchFunc<ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>,
                 AllCudaBlockSizes>(
        {static_cast<int64_t>(input.dtype()), block_size},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kBlockSize = ListGet<1>(list_tag);

          auto weight_data = weight.has_value()
                                 ? reinterpret_cast<const T*>(weight->data())
                                 : nullptr;
#if defined(WITH_METAX)
          if constexpr (Backend::kDeviceType == Device::Type::kMetax &&
                        (IsFP16<Backend::kDeviceType, T> ||
                         IsBFloat16<Backend::kDeviceType, T>)) {
            const int64_t si = input_strides_[input_strides_.size() - 2];
            const int64_t sr = residual_strides_[residual_strides_.size() - 2];
            const bool ok =
                num_tokens_ <= 32 && dim_ >= 256 && dim_ <= 4096 &&
                (dim_ % 8 == 0) && (si % 8 == 0) && (sr % 8 == 0) &&
                ((reinterpret_cast<std::uintptr_t>(input.data()) % 16) == 0) &&
                ((reinterpret_cast<std::uintptr_t>(residual.data()) % 16) ==
                 0) &&
                (weight_data == nullptr ||
                 (reinterpret_cast<std::uintptr_t>(weight_data) % 16) == 0);
            if (ok) {
              FusedAddRmsNormCached512Kernel<Backend::kDeviceType, float, T>
                  <<<static_cast<uint32_t>(num_tokens_), 512, 0, cuda_stream>>>(
                      reinterpret_cast<T*>(input.data()), si,
                      reinterpret_cast<T*>(residual.data()), sr, weight_data,
                      static_cast<int>(dim_), epsilon_);
              return;
            }
          }
#endif
          FusedAddRmsNormKernel<kBlockSize, Backend::kDeviceType, float, T>
              <<<static_cast<uint32_t>(num_tokens_), kBlockSize, 0,
                 cuda_stream>>>(reinterpret_cast<T*>(input.data()),
                                input_strides_[input_strides_.size() - 2],
                                reinterpret_cast<T*>(residual.data()),
                                residual_strides_[residual_strides_.size() - 2],
                                weight_data, dim_, epsilon_);
        },
        "CudaFusedAddRmsNorm::operator()");
  }
};

}  // namespace infini::ops

#endif
