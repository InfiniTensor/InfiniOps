#ifndef INFINI_OPS_CUDA_TANH_KERNEL_H_
#define INFINI_OPS_CUDA_TANH_KERNEL_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "base/tanh.h"
#include "common/generic_utils.h"
#include "host_range_profiler.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/tanh/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaTanh : public Tanh {
 public:
  CudaTanh(const Tensor input, Tensor out) : Tanh{input, out} {
    ndim_ = out.ndim();
    output_size_ = out.numel();
    out_type_ = out.dtype();
    is_out_contiguous_ = out.IsContiguous();
    is_input_contiguous_ = (input.shape() == out.shape()) && input.IsContiguous();

    const size_t shape_size = ndim_ * sizeof(Tensor::Size);
    const size_t strides_size = ndim_ * sizeof(Tensor::Stride);
    const size_t metadata_size = 2 * (shape_size + strides_size);
    if (!metadata_size) return;
    std::vector<std::byte> metadata(metadata_size);
    auto *d_metadata = metadata_.Allocate(metadata_size);
    size_t offset = 0;
    d_input_shape_ = reinterpret_cast<Tensor::Size *>(d_metadata + offset);
    std::memcpy(metadata.data() + offset, input_shape_.data(), shape_size);
    offset += shape_size;
    d_out_shape_ = reinterpret_cast<Tensor::Size *>(d_metadata + offset);
    std::memcpy(metadata.data() + offset, out_shape_.data(), shape_size);
    offset += shape_size;
    d_input_strides_ = reinterpret_cast<Tensor::Stride *>(d_metadata + offset);
    std::memcpy(metadata.data() + offset, input_strides_.data(), strides_size);
    offset += strides_size;
    d_out_strides_ = reinterpret_cast<Tensor::Stride *>(d_metadata + offset);
    std::memcpy(metadata.data() + offset, out_strides_.data(), strides_size);
    if (Backend::Memcpy(d_metadata, metadata.data(), metadata_size,
                        Backend::kMemcpyHostToDevice) != Backend::kSuccess)
      throw std::runtime_error("CudaTanh metadata copy failed");
    (void)input;
    (void)out;
  }

  void operator()(const Tensor input, Tensor out) const override {
    if (output_size_ == 0) return;
    [[maybe_unused]] HostRangeScope host_range_backend_submit{
        HostRangeLayer::kBackendSubmit};
    DispatchFunc<AllTypes, AllCudaBlockSizes>(
        {static_cast<int64_t>(out_type_), block_size_},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kBlockSize = ListGet<1>(list_tag);
          auto stream = static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
          dim3 blockDims(
              std::min(static_cast<Tensor::Size>(block_size_), output_size_));
          dim3 gridDims(utils::CeilDiv(output_size_, blockDims.x));
          T *d_out = reinterpret_cast<T *>(out.data());
          const T *d_input = reinterpret_cast<const T *>(input.data());
          TanhKernel<Backend::kDeviceType, T, kBlockSize>
              <<<gridDims, blockDims, 0, stream>>>(
                  d_out, d_input, d_out_shape_, d_input_shape_, d_out_strides_,
                  d_input_strides_, output_size_, ndim_, is_out_contiguous_,
                  is_input_contiguous_);
        },
        "CudaTanh::operator()");
  }

 private:
  size_t ndim_{0};
  size_t output_size_{0};
  DataType out_type_{};
  bool is_out_contiguous_{true};
  bool is_input_contiguous_{true};
  const int block_size_ =
      RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();
  CudaDeviceBuffer<Backend> metadata_;
  Tensor::Size *d_input_shape_{nullptr};
  Tensor::Size *d_out_shape_{nullptr};
  Tensor::Stride *d_input_strides_{nullptr};
  Tensor::Stride *d_out_strides_{nullptr};
};

}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_TANH_KERNEL_H_
