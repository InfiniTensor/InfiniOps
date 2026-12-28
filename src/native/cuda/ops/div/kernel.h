#ifndef INFINI_OPS_CUDA_DIV_KERNEL_H_
#define INFINI_OPS_CUDA_DIV_KERNEL_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "base/div.h"
#include "common/generic_utils.h"
#include "host_range_profiler.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/div/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaDiv : public Div {
public:
  CudaDiv(const Tensor input, const Tensor other, Tensor out)
      : Div{input, other, out},
        ndim_{out.ndim()},
        output_size_{out.numel()},
        is_out_contiguous_{out.IsContiguous()},
        is_input_contiguous_{input.shape() == out.shape() && input.IsContiguous()},
        is_other_contiguous_{other.shape() == out.shape() && other.IsContiguous()},
        input_broadcast_strides_{BroadcastStrides(input, out)},
        other_broadcast_strides_{BroadcastStrides(other, out)} {
    assert(!out.HasBroadcastDim() &&
           "the output of `Div` should NOT have broadcasted dim!");
    assert(input_type_ == other_type_ && other_type_ == out_type_ &&
           "operator `Div` requires all input and output Tensors to have the "
           "same dtype");
    const size_t shape_size = ndim_ * sizeof(*d_input_shape_);
    const size_t strides_size = ndim_ * sizeof(*d_input_strides_);
    const size_t metadata_size = 3 * (shape_size + strides_size);
    if (!metadata_size) return;
    std::vector<std::byte> metadata(metadata_size);

    auto* d_metadata_ = metadata_.Allocate(metadata_size);

    size_t offset = 0;
    d_input_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, out_shape_.data(), shape_size);
    offset += shape_size;

    d_other_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, out_shape_.data(), shape_size);
    offset += shape_size;

    d_out_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, out_shape_.data(), shape_size);
    offset += shape_size;

    d_input_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, input_broadcast_strides_.data(), strides_size);
    offset += strides_size;

    d_other_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, other_broadcast_strides_.data(), strides_size);
    offset += strides_size;

    d_out_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, out_strides_.data(), strides_size);

    if (Backend::Memcpy(d_metadata_, metadata.data(), metadata_size,
                        Backend::kMemcpyHostToDevice) != Backend::kSuccess) {
      throw std::runtime_error("CudaDiv metadata copy failed");
    }
  }

  void operator()(const Tensor input, const Tensor other,
                  Tensor out) const override {
    if (output_size_ == 0) {
      return;
    }

    [[maybe_unused]] HostRangeScope host_range_backend_submit{
        HostRangeLayer::kBackendSubmit};

    DispatchFunc<
        List<DataType::kFloat16, DataType::kBFloat16, DataType::kFloat32>,
        AllCudaBlockSizes>(
        {static_cast<int64_t>(out_type_), block_size_},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kBlockSize = ListGet<1>(list_tag);

          auto cuda_stream =
              static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
          dim3 blockDims(
              std::min(static_cast<Tensor::Size>(block_size_), output_size_));
          dim3 gridDims(utils::CeilDiv(output_size_, blockDims.x));

          T* d_out = reinterpret_cast<T*>(out.data());
          const T* d_input = reinterpret_cast<const T*>(input.data());
          const T* d_other = reinterpret_cast<const T*>(other.data());

          DivKernel<Backend::kDeviceType, T, kBlockSize>
              <<<gridDims, blockDims, 0, cuda_stream>>>(
                  d_out, d_input, d_other, d_out_shape_, d_out_strides_,
                  d_input_strides_, d_other_strides_, output_size_, ndim_,
                  is_out_contiguous_, is_input_contiguous_, is_other_contiguous_);
        },
        "CudaDiv::operator()");
  }

  void operator()(const Tensor, const Tensor, const std::optional<std::string>,
                  Tensor) const override {
    throw std::invalid_argument(
        "CUDA Div does not support the rounding_mode overload");
  }

  void operator()(Tensor, const Tensor) const override {
    throw std::invalid_argument("CUDA Div requires an explicit output");
  }

  void operator()(Tensor, const Tensor,
                  const std::optional<std::string>) const override {
    throw std::invalid_argument("CUDA Div requires an explicit output");
  }

  void operator()(const Tensor, double, Tensor) const override {
    throw std::invalid_argument("CUDA Div requires a tensor divisor");
  }

  void operator()(const Tensor, double, const std::optional<std::string>,
                  Tensor) const override {
    throw std::invalid_argument("CUDA Div requires a tensor divisor");
  }

 private:
  static Tensor::Strides BroadcastStrides(const Tensor& tensor,
                                          const Tensor& out) {
    assert(tensor.ndim() <= out.ndim() &&
           "operator `Div` input rank must not exceed output rank");
    Tensor::Strides strides(out.ndim(), 0);
    const auto offset = out.ndim() - tensor.ndim();

    for (Tensor::Size i = 0; i < tensor.ndim(); ++i) {
      assert((tensor.size(i) == 1 || tensor.size(i) == out.size(i + offset)) &&
             "operator `Div` input shape is not broadcast-compatible with "
             "output shape");
      strides[i + offset] = tensor.size(i) == 1 ? 0 : tensor.stride(i);
    }

    return strides;
  }

  const Tensor::Size ndim_;
  const Tensor::Size output_size_;
  const int block_size_ =
      RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();
  const bool is_out_contiguous_;
  const bool is_input_contiguous_;
  const bool is_other_contiguous_;
  Tensor::Strides input_broadcast_strides_;
  Tensor::Strides other_broadcast_strides_;
  CudaDeviceBuffer<Backend> metadata_;

  Tensor::Size* d_input_shape_{nullptr};
  Tensor::Size* d_other_shape_{nullptr};
  Tensor::Size* d_out_shape_{nullptr};

  Tensor::Stride* d_input_strides_{nullptr};
  Tensor::Stride* d_other_strides_{nullptr};
  Tensor::Stride* d_out_strides_{nullptr};
};

}  // namespace infini::ops

#endif
