#pragma once

#include "dispatcher.h"
#include "native/cuda/ops/fused_add_rms_norm/kernel.cuh"
#include "native/cuda/runtime_utils.h"

#include <cstddef>
#include <cstdint>

namespace infini::ops::cuda_style {

template <class Backend>
void submit_fused_add_rms_norm(typename Backend::Stream stream, void *input,
                               void *residual, const void *weight,
                               DataType dtype, std::int64_t input_stride,
                               std::int64_t residual_stride, std::size_t rows,
                               std::size_t width, float epsilon, int block = 0) {
  constexpr auto device = Backend::kDeviceType;
  const auto block_size = block ? block : RuntimeUtils<device>::GetOptimalBlockSize();
  DispatchFunc<ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>, AllCudaBlockSizes>(
      {static_cast<std::int64_t>(dtype), block_size},
      [&](auto tag) {
        using T = TypeMapType<device, ListGet<0>(tag)>;
        constexpr auto threads = ListGet<1>(tag);
        FusedAddRmsNormKernel<threads, device, float, T>
            <<<static_cast<std::uint32_t>(rows), threads, 0, stream>>>(
                static_cast<T *>(input), input_stride, static_cast<T *>(residual),
                residual_stride, static_cast<const T *>(weight), width, epsilon);
      },
      "CudaFusedAddRmsNorm::operator()");
}

} // namespace infini::ops::cuda_style
