#ifndef INFINI_OPS_CUDA_SUM_KERNEL_H_
#define INFINI_OPS_CUDA_SUM_KERNEL_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include "base/sum.h"
#include "common/generic_utils.h"
#include "data_type.h"
#include "host_range_profiler.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/sum/sum_kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaSum : public Sum {
 public:
  CudaSum(const Tensor input, const std::optional<std::vector<int64_t>> dim,
          const bool keepdim, const std::optional<DataType> dtype, Tensor out)
      : Sum(input, dim, keepdim, dtype, out) {
    if (!dim || dim->size() != 1) {
      throw std::invalid_argument(
          "CudaSum requires exactly one reduction dimension");
    }
  }

  void operator()(const Tensor input,
                  const std::optional<std::vector<int64_t>> dim,
                  const bool keepdim, const std::optional<DataType> dtype,
                  Tensor out) const override {
    const auto output_count = out.numel();
    if (output_count == 0) return;

    [[maybe_unused]] HostRangeScope host_range_backend_submit{
        HostRangeLayer::kBackendSubmit};

    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    dim3 block(std::min(static_cast<Tensor::Size>(block_size_), output_count));
    dim3 grid(utils::CeilDiv(output_count, block.x));

    DispatchFunc<
        List<DataType::kFloat16, DataType::kBFloat16, DataType::kFloat32>,
        AllCudaBlockSizes>(
        {static_cast<int64_t>(input_type_), block_size_},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kBlockSize = ListGet<1>(list_tag);

          sum_detail::Layout layout;
          layout.rank = static_cast<std::int32_t>(input.shape().size());
          layout.axis = static_cast<std::int32_t>((*dim_)[0]);
          layout.reduce_length =
              static_cast<std::int64_t>(input.shape()[layout.axis]);
          for (std::int32_t d = 0; d < layout.rank; ++d) {
            layout.shape[d] = static_cast<std::int64_t>(input.shape()[d]);
            layout.stride[d] = static_cast<std::int64_t>(input.strides()[d]);
          }

          sum_detail::SumKernel<Backend::kDeviceType, T, kBlockSize>
              <<<grid, block, 0, cuda_stream>>>(
                  reinterpret_cast<const T*>(input.data()),
                  reinterpret_cast<T*>(out.data()), layout, output_count);
        },
        "CudaSum::operator()");
  }

 private:
  const int block_size_ =
      RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_SUM_KERNEL_H_
