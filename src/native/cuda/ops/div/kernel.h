#ifndef INFINI_OPS_CUDA_DIV_KERNEL_H_
#define INFINI_OPS_CUDA_DIV_KERNEL_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "base/div.h"
#include "common/generic_utils.h"
#include "common/op_utils/validation.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/ops/div/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaDiv : public Div {
 public:
  static bool supports(const Tensor& input, const Tensor& other,
                       const Tensor& out) {
    return CheckLayout(input, other, out);
  }

  CudaDiv(const Tensor input, const Tensor other, Tensor out)
      : Div(input, other, out) {
    if (!CheckLayout(input, other, out)) {
      throw std::invalid_argument("unsupported CUDA Div operands");
    }
    if (!out.numel()) return;

    block_size_ = RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();
    out_contiguous_ = out.IsContiguous();
    input_contiguous_ = input_shape_ == out_shape_ && input.IsContiguous();
    other_contiguous_ = other_shape_ == out_shape_ && other.IsContiguous();
    if (out_contiguous_ && input_contiguous_ && other_contiguous_) return;

    const auto rank = out.ndim();
    const auto shape_bytes = rank * sizeof(Tensor::Size);
    const auto stride_bytes = rank * sizeof(Tensor::Stride);
    std::vector<std::byte> host(shape_bytes + 3 * stride_bytes);
    auto* device = metadata_.Allocate(host.size());
    std::memcpy(host.data(), out_shape_.data(), shape_bytes);
    d_shape_ = reinterpret_cast<const Tensor::Size*>(device);
    const auto copy_strides = [&](size_t i, const Tensor::Strides& strides) {
      const auto offset = shape_bytes + i * stride_bytes;
      std::memcpy(host.data() + offset, strides.data(), stride_bytes);
      return reinterpret_cast<const Tensor::Stride*>(device + offset);
    };
    d_out_strides_ = copy_strides(0, out_strides_);
    d_input_strides_ = copy_strides(1, BroadcastStrides(input, rank));
    d_other_strides_ = copy_strides(2, BroadcastStrides(other, rank));
    if (Backend::Memcpy(device, host.data(), host.size(),
                        Backend::kMemcpyHostToDevice) != Backend::kSuccess) {
      throw std::runtime_error("CudaDiv metadata copy failed");
    }
  }

  void operator()(const Tensor input, const Tensor other,
                  Tensor out) const override {
    const auto count = out.numel();
    if (!count) return;
    const auto grid = utils::CeilDiv(count, block_size_);
    if (grid > std::numeric_limits<int>::max()) {
      throw std::length_error("CUDA Div grid exceeds the launch limit");
    }
    const auto stream = static_cast<typename Backend::Stream>(stream_);
    [[maybe_unused]] HostRangeScope range{HostRangeLayer::kBackendSubmit};
    DispatchFunc<
        List<DataType::kFloat16, DataType::kBFloat16, DataType::kFloat32>,
        AllCudaBlockSizes>(
        {static_cast<int64_t>(out_type_), block_size_},
        [&](auto tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(tag)>;
          constexpr int kBlockSize = ListGet<1>(tag);
          DivKernel<Backend::kDeviceType, T, kBlockSize>
              <<<grid, kBlockSize, 0, stream>>>(
                  static_cast<T*>(out.data()),
                  static_cast<const T*>(input.data()),
                  static_cast<const T*>(other.data()), d_shape_, d_out_strides_,
                  d_input_strides_, d_other_strides_, count, out_shape_.size(),
                  out_contiguous_, input_contiguous_, other_contiguous_);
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
  static Tensor::Strides BroadcastStrides(const Tensor& tensor, size_t rank) {
    Tensor::Strides strides(rank, 0);
    const auto offset = rank - tensor.ndim();
    for (size_t i = 0; i < tensor.ndim(); ++i) {
      if (tensor.size(i) != 1) strides[offset + i] = tensor.stride(i);
    }
    return strides;
  }

  static bool CheckStrides(const Tensor& tensor, bool output) {
    if (tensor.strides().size() != tensor.ndim()) return false;
    const auto width = tensor.element_size();
    const auto limit = std::numeric_limits<size_t>::max() / width;
    size_t span = 1;
    std::vector<std::pair<size_t, size_t>> axes;
    for (size_t i = 0; i < tensor.ndim(); ++i) {
      if (tensor.stride(i) < 0) return false;
      if (tensor.size(i) == 0) return true;
      if (tensor.size(i) == 1) continue;
      const auto stride = static_cast<size_t>(tensor.stride(i));
      const auto extent = tensor.size(i) - 1;
      if (stride > (limit - span) / extent) return false;
      span += extent * stride;
      if (output) axes.emplace_back(stride, extent);
    }
    
    std::sort(axes.begin(), axes.end());
    size_t required = 1;
    for (const auto& [stride, extent] : axes) {
      if (stride < required) return false;
      required += stride * extent;
    }
    return true;
  }

  static bool CheckLayout(const Tensor& input, const Tensor& other,
                          const Tensor& out) {
    const auto type = out.dtype();
    return (type == DataType::kFloat32 || type == DataType::kFloat16 ||
            type == DataType::kBFloat16) &&
           input.dtype() == type && other.dtype() == type &&
           validation::IsBroadcastShape(Tensor::Shape(input.shape()),
                                        Tensor::Shape(other.shape()),
                                        Tensor::Shape(out.shape())) &&
           CheckStrides(input, false) && CheckStrides(other, false) &&
           CheckStrides(out, true);
  }

  int block_size_{0};
  bool out_contiguous_{false};
  bool input_contiguous_{false};
  bool other_contiguous_{false};
  CudaDeviceBuffer<Backend> metadata_;
  const Tensor::Size* d_shape_{nullptr};
  const Tensor::Stride* d_out_strides_{nullptr};
  const Tensor::Stride* d_input_strides_{nullptr};
  const Tensor::Stride* d_other_strides_{nullptr};
};

}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_DIV_KERNEL_H_
