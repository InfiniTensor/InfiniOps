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

// Elementwise Div (tensor/tensor or tensor/scalar).
// The Div base class only carries shapes/strides/types, so geometry needed by
// the kernel (ndim, element count, contiguity) is derived here.
template <typename Backend>
class CudaDiv : public Div {
 public:
  CudaDiv(const Tensor input, const Tensor other, Tensor out)
      : Div{input, other, out} {
    InitGeometry(input, other, out);
    StageMetadata(input, other, out);
  }

  CudaDiv(const Tensor input, const Tensor other,
          const std::optional<std::string> rounding_mode, Tensor out)
      : Div{input, other, rounding_mode, out} {
    InitGeometry(input, other, out);
    StageMetadata(input, other, out);
  }

  CudaDiv(Tensor input, double other, Tensor out)
      : Div{input, other, out} {
    other_is_scalar_ = true;
    scalar_ = other;
    InitGeometry(input, input, out);
    StageMetadata(input, input, out);
  }

  CudaDiv(Tensor input, double other,
          const std::optional<std::string> rounding_mode, Tensor out)
      : Div{input, other, rounding_mode, out} {
    other_is_scalar_ = true;
    scalar_ = other;
    InitGeometry(input, input, out);
    StageMetadata(input, input, out);
  }

  void operator()(const Tensor input, const Tensor other,
                  Tensor out) const override {
    Launch(input, other, out);
  }

  void operator()(const Tensor input, const Tensor other,
                  const std::optional<std::string> rounding_mode,
                  Tensor out) const override {
    (void)rounding_mode;
    Launch(input, other, out);
  }

  void operator()(Tensor input, const Tensor other) const override {
    // Deprecated overload without an explicit output tensor: unsupported.
    (void)input;
    (void)other;
    throw std::runtime_error("CudaDiv: 2-arg overload requires an output tensor");
  }

  void operator()(Tensor input, const Tensor other,
                  const std::optional<std::string> rounding_mode) const override {
    (void)input;
    (void)other;
    (void)rounding_mode;
    throw std::runtime_error("CudaDiv: 2-arg overload requires an output tensor");
  }

  void operator()(const Tensor input, double other,
                  Tensor out) const override {
    Launch(input, input, out, true, other);
  }

  void operator()(const Tensor input, double other,
                  const std::optional<std::string> rounding_mode,
                  Tensor out) const override {
    (void)rounding_mode;
    Launch(input, input, out, true, other);
  }

 private:
  void InitGeometry(const Tensor &input, const Tensor &other, const Tensor &out) {
    ndim_ = out.ndim();
    output_size_ = out.numel();
    out_type_ = out.dtype();
    is_out_contiguous_ = out.IsContiguous();
    is_input_contiguous_ = (input.shape() == out.shape()) && input.IsContiguous();
    is_other_contiguous_ = (other.shape() == out.shape()) && other.IsContiguous();
    auto assign_shape = [](std::vector<size_t> &dst, const auto &src) {
      dst.assign(src.begin(), src.end());
    };
    auto assign_stride = [](std::vector<ptrdiff_t> &dst, const auto &src) {
      dst.assign(src.begin(), src.end());
    };
    if (!is_other_contiguous_ && !other_is_scalar_) {
      assign_shape(my_other_shape_, other.shape());
      assign_stride(my_other_strides_, other.strides());
    } else {
      assign_shape(my_other_shape_, out.shape());
      assign_stride(my_other_strides_, out.strides());
    }
    assign_shape(my_input_shape_, input.shape());
    assign_stride(my_input_strides_, input.strides());
    assign_shape(my_out_shape_, out.shape());
    assign_stride(my_out_strides_, out.strides());
  }

  void StageMetadata(const Tensor &input, const Tensor &other, const Tensor &out) {
    const size_t shape_size = ndim_ * sizeof(Tensor::Size);
    const size_t strides_size = ndim_ * sizeof(Tensor::Stride);
    const size_t metadata_size = 3 * (shape_size + strides_size);
    if (!metadata_size) return;
    std::vector<std::byte> metadata(metadata_size);
    auto *d_metadata = metadata_.Allocate(metadata_size);
    size_t offset = 0;
    d_input_shape_ = reinterpret_cast<Tensor::Size *>(d_metadata + offset);
    std::memcpy(metadata.data() + offset, my_input_shape_.data(), shape_size);
    offset += shape_size;
    d_other_shape_ = reinterpret_cast<Tensor::Size *>(d_metadata + offset);
    std::memcpy(metadata.data() + offset, my_other_shape_.data(), shape_size);
    offset += shape_size;
    d_out_shape_ = reinterpret_cast<Tensor::Size *>(d_metadata + offset);
    std::memcpy(metadata.data() + offset, my_out_shape_.data(), shape_size);
    offset += shape_size;
    d_input_strides_ = reinterpret_cast<Tensor::Stride *>(d_metadata + offset);
    std::memcpy(metadata.data() + offset, my_input_strides_.data(), strides_size);
    offset += strides_size;
    d_other_strides_ = reinterpret_cast<Tensor::Stride *>(d_metadata + offset);
    std::memcpy(metadata.data() + offset, my_other_strides_.data(), strides_size);
    offset += strides_size;
    d_out_strides_ = reinterpret_cast<Tensor::Stride *>(d_metadata + offset);
    std::memcpy(metadata.data() + offset, my_out_strides_.data(), strides_size);
    if (Backend::Memcpy(d_metadata, metadata.data(), metadata_size,
                        Backend::kMemcpyHostToDevice) != Backend::kSuccess)
      throw std::runtime_error("CudaDiv metadata copy failed");
    (void)input;
    (void)other;
    (void)out;
  }

  void Launch(const Tensor &input, const Tensor &other, const Tensor &out,
              bool other_is_scalar = false, double scalar = 1.0) const {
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
          T *d_out = reinterpret_cast<T *>(const_cast<void *>(out.data()));
          const T *d_input = reinterpret_cast<const T *>(input.data());
          const T *d_other = reinterpret_cast<const T *>(other.data());
          DivKernel<Backend::kDeviceType, T, kBlockSize>
              <<<gridDims, blockDims, 0, stream>>>(
                  d_out, d_input, d_other, reinterpret_cast<const Tensor::Size *>(my_out_shape_.data()),
                  reinterpret_cast<const Tensor::Size *>(my_input_shape_.data()),
                  reinterpret_cast<const Tensor::Size *>(my_other_shape_.data()),
                  reinterpret_cast<const Tensor::Stride *>(my_out_strides_.data()),
                  reinterpret_cast<const Tensor::Stride *>(my_input_strides_.data()),
                  reinterpret_cast<const Tensor::Stride *>(my_other_strides_.data()),
                  output_size_, ndim_, is_out_contiguous_,
                  is_input_contiguous_, is_other_contiguous_, other_is_scalar,
                  scalar);
        },
        "CudaDiv::operator()");
  }

  bool other_is_scalar_{false};
  double scalar_{1.0};
  std::vector<size_t> my_input_shape_, my_other_shape_, my_out_shape_;
  std::vector<ptrdiff_t> my_input_strides_, my_other_strides_, my_out_strides_;
  size_t ndim_{0};
  size_t output_size_{0};
  DataType out_type_{};
  bool is_out_contiguous_{true};
  bool is_input_contiguous_{true};
  bool is_other_contiguous_{true};
  const int block_size_ =
      RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();
  CudaDeviceBuffer<Backend> metadata_;
  Tensor::Size *d_input_shape_{nullptr};
  Tensor::Size *d_other_shape_{nullptr};
  Tensor::Size *d_out_shape_{nullptr};
  Tensor::Stride *d_input_strides_{nullptr};
  Tensor::Stride *d_other_strides_{nullptr};
  Tensor::Stride *d_out_strides_{nullptr};
};

}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_DIV_KERNEL_H_
