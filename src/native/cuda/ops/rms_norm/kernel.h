#ifndef INFINI_OPS_CUDA_RMS_NORM_KERNEL_H_
#define INFINI_OPS_CUDA_RMS_NORM_KERNEL_H_

#include <cassert>
#include <cstdint>

#include "base/rms_norm.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/rms_norm/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaRmsNorm : public RmsNorm {
 public:
  using RmsNorm::RmsNorm;

  static bool supports(const Tensor input, const Tensor weight, float,
                       const Tensor out) {
    return NativeSupports(input, weight, out);
  }

  static bool supports(const Tensor input, const Tensor weight,
                       const Tensor out) {
    return NativeSupports(input, weight, out);
  }

  void operator()(const Tensor input, const Tensor weight, float eps,
                  Tensor out) const override {
    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);

    auto stride_input_batch = input_strides_.size() > 1 ? input_strides_[0] : 0;
    auto stride_input_nhead =
        input_strides_.size() > 1 ? input_strides_[1] : input_strides_[0];
    auto stride_out_batch = out_strides_.size() > 1 ? out_strides_[0] : 0;
    auto stride_out_nhead =
        out_strides_.size() > 1 ? out_strides_[1] : out_strides_[0];

    uint32_t num_blocks = static_cast<uint32_t>(batch_size_ * nhead_);

    assert(out.dtype() == input.dtype());

    int block_size = RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();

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

#if defined(WITH_METAX)
          if constexpr (Backend::kDeviceType == Device::Type::kMetax &&
                        (IsFP16<Backend::kDeviceType, T> ||
                         IsBFloat16<
                             Backend::kDeviceType,
                             T>)&&(IsFP16<Backend::kDeviceType, TWeight> ||
                                   IsBFloat16<Backend::kDeviceType, TWeight>)) {
            if (num_blocks <= 32 && (dim_ == 256 || dim_ == 512) &&
                (batch_size_ == 1 || stride_input_batch % 4 == 0) &&
                (nhead_ == 1 || stride_input_nhead % 4 == 0) &&
                (batch_size_ == 1 || stride_out_batch % 4 == 0) &&
                (nhead_ == 1 || stride_out_nhead % 4 == 0) &&
                ((reinterpret_cast<std::uintptr_t>(input.data()) % 8) == 0) &&
                ((reinterpret_cast<std::uintptr_t>(weight.data()) % 8) == 0) &&
                ((reinterpret_cast<std::uintptr_t>(out.data()) % 8) == 0)) {
              RmsNorm1WaveExactKernel<Backend::kDeviceType, float, T, TWeight>
                  <<<num_blocks, 64, 0, cuda_stream>>>(
                      reinterpret_cast<T*>(out.data()), stride_out_batch,
                      stride_out_nhead,
                      reinterpret_cast<const T*>(input.data()),
                      stride_input_batch, stride_input_nhead,
                      reinterpret_cast<const TWeight*>(weight.data()), nhead_,
                      static_cast<int>(dim_), eps);
              return;
            }
            if (num_blocks <= 32 && dim_ > 512 && dim_ <= 4096 &&
                (dim_ % 8 == 0) &&
                (batch_size_ == 1 || stride_input_batch % 8 == 0) &&
                (nhead_ == 1 || stride_input_nhead % 8 == 0) &&
                (batch_size_ == 1 || stride_out_batch % 8 == 0) &&
                (nhead_ == 1 || stride_out_nhead % 8 == 0) &&
                ((reinterpret_cast<std::uintptr_t>(input.data()) % 16) == 0) &&
                ((reinterpret_cast<std::uintptr_t>(weight.data()) % 16) == 0) &&
                ((reinterpret_cast<std::uintptr_t>(out.data()) % 16) == 0)) {
              RmsNormCached512Kernel<Backend::kDeviceType, float, T, TWeight>
                  <<<num_blocks, 512, 0, cuda_stream>>>(
                      reinterpret_cast<T*>(out.data()), stride_out_batch,
                      stride_out_nhead,
                      reinterpret_cast<const T*>(input.data()),
                      stride_input_batch, stride_input_nhead,
                      reinterpret_cast<const TWeight*>(weight.data()), nhead_,
                      static_cast<int>(dim_), eps);
              return;
            }
          }
#endif
          RmsNormKernel<kBlockSize, Backend::kDeviceType, float, T, TWeight>
              <<<num_blocks, kBlockSize, 0, cuda_stream>>>(
                  reinterpret_cast<T*>(out.data()), stride_out_batch,
                  stride_out_nhead, reinterpret_cast<const T*>(input.data()),
                  stride_input_batch, stride_input_nhead,
                  reinterpret_cast<const TWeight*>(weight.data()), nhead_, dim_,
                  eps);
        },
        "CudaRmsNorm::operator()");
  }
};

}  // namespace infini::ops

#endif
