#ifndef INFINI_OPS_CUDA_PLE_PAGED_DEPTHWISE_CONV1D_KERNEL_H_
#define INFINI_OPS_CUDA_PLE_PAGED_DEPTHWISE_CONV1D_KERNEL_H_

#include <cstddef>

#include "base/ple_paged_depthwise_conv1d.h"
#include "common/generic_utils.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/ple_paged_depthwise_conv1d/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaPlePagedDepthwiseConv1d : public PlePagedDepthwiseConv1d {
 public:
  using PlePagedDepthwiseConv1d::PlePagedDepthwiseConv1d;

  void operator()(const Tensor input, const Tensor weight, Tensor state,
                  const Tensor init_indices, const Tensor final_indices,
                  int64_t dilation, Tensor out) const override {
    // Validate live addresses on every submission, including cache hits.
    const auto overlaps = [](const Tensor& a, const Tensor& b) {
      const auto x = reinterpret_cast<uintptr_t>(a.data()),
                 y = reinterpret_cast<uintptr_t>(b.data());
      return a.numel() && b.numel() &&
             (x <= y ? y - x < a.numel() * a.element_size()
                     : x - y < b.numel() * b.element_size());
    };
    for (const auto& src : {input, weight, init_indices, final_indices}) {
      if (overlaps(src, out) || overlaps(src, state))
        throw std::invalid_argument(
            "PLE convolution source overlaps output or state");
    }
    if (overlaps(out, state))
      throw std::invalid_argument("PLE output overlaps state");
    const int64_t sequence = static_cast<int64_t>(input.size(1));
    const int64_t channels = static_cast<int64_t>(input.size(2));
    const int64_t kernel = static_cast<int64_t>(weight.size(2));
    const int64_t batch = static_cast<int64_t>(input.size(0));
    if (batch == 0 || sequence == 0 || channels == 0) return;
    constexpr int kBlockSize = 256;
    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    const dim3 grid(
        static_cast<unsigned>(batch),
        static_cast<unsigned>((channels + kBlockSize - 1) / kBlockSize));
    DispatchFunc<AllFloatTypes, List<DataType::kInt32, DataType::kInt64>>(
        {static_cast<int64_t>(input.dtype()),
         static_cast<int64_t>(init_indices.dtype())},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          using I = TypeMapType<Backend::kDeviceType, ListGet<1>(list_tag)>;
          PlePagedDepthwiseConv1dKernel<T, I, kBlockSize>
              <<<grid, kBlockSize, 0, cuda_stream>>>(
                  reinterpret_cast<T*>(out.data()),
                  reinterpret_cast<const T*>(input.data()),
                  reinterpret_cast<const T*>(weight.data()),
                  reinterpret_cast<T*>(state.data()),
                  reinterpret_cast<const I*>(init_indices.data()),
                  reinterpret_cast<const I*>(final_indices.data()), sequence,
                  channels, kernel, dilation, state.size(0));
        },
        "CudaPlePagedDepthwiseConv1d::operator()");
  }
};

}  // namespace infini::ops
#endif
