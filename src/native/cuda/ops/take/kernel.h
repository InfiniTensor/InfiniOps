#ifndef INFINI_OPS_CUDA_TAKE_KERNEL_H_
#define INFINI_OPS_CUDA_TAKE_KERNEL_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "base/take.h"
#include "common/generic_utils.h"
#include "data_type.h"
#include "host_range_profiler.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/take/take_kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaTake : public Take {
 public:
  CudaTake(const Tensor input, const Tensor index, Tensor out)
      : Take(input, index, out) {}

  void operator()(const Tensor input, const Tensor index,
                  Tensor out) const override {
    const auto output_count = out.numel();
    if (output_count == 0) return;

    [[maybe_unused]] HostRangeScope host_range_backend_submit{
        HostRangeLayer::kBackendSubmit};

    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    dim3 block(std::min(static_cast<Tensor::Size>(block_size_), output_count));
    dim3 grid(utils::CeilDiv(output_count, block.x));

    DispatchFunc<AllTypes, AllCudaBlockSizes>(
        {static_cast<int64_t>(input_type_), block_size_},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kBlockSize = ListGet<1>(list_tag);

          TakeKernel<T, kBlockSize><<<grid, block, 0, cuda_stream>>>(
              reinterpret_cast<const T*>(input.data()),
              reinterpret_cast<const std::int64_t*>(index.data()),
              reinterpret_cast<T*>(out.data()),
              static_cast<std::int64_t>(input.numel()), output_count);
        },
        "CudaTake::operator()");
  }

 private:
  const int block_size_ =
      RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_TAKE_KERNEL_H_
