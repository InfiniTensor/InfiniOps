#pragma once

#include <infini/ops/runtime.h>

#include "common/generic_utils.h"
#include "dispatcher.h"
#include "native/cuda/device_buffer.h"
#include "../metadata.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/runtime_utils.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace infini::ops::cuda_style {

template <class Backend, class KernelPolicy,
          class Metadata = LocalMetadata<CudaDeviceBuffer<Backend>>> class BinarySubmission {
  static constexpr auto device = Backend::kDeviceType;

public:
  BinarySubmission(const Tensor &input, const Tensor &other, const Tensor &out)
      : BinarySubmission(out, broadcast_strides(input, out), broadcast_strides(other, out),
                         input.shape() == out.shape() && input.IsContiguous(),
                         other.shape() == out.shape() && other.IsContiguous()) {}

  // The old base object has already prepared broadcast strides. Borrow them
  // for the metadata upload so the compatibility path prepares them once.
  BinarySubmission(const Tensor &out, const Tensor::Strides &input_strides,
                   const Tensor::Strides &other_strides, bool input_contiguous,
                   bool other_contiguous)
      : elements_(out.numel()), rank_(out.ndim()), dtype_(out.dtype()),
        input_contiguous_(input_contiguous), other_contiguous_(other_contiguous),
        out_contiguous_(out.IsContiguous()) {
    if (!rank_ || !elements_ || (input_contiguous_ && other_contiguous_ && out_contiguous_))
      return;
    const auto shape_bytes = rank_ * sizeof(Tensor::Size);
    const auto stride_bytes = rank_ * sizeof(Tensor::Stride);
    std::vector<std::byte> host(3 * (shape_bytes + stride_bytes));
    auto *data = metadata_.Allocate(host.size());
    std::size_t offset = 0;
    const auto append = [&](auto *source, auto *&target, std::size_t bytes) {
      using Element = std::remove_pointer_t<std::decay_t<decltype(target)>>;
      target = reinterpret_cast<Element *>(data + offset);
      std::memcpy(host.data() + offset, source, bytes);
      offset += bytes;
    };
    append(out.shape().data(), input_shape_, shape_bytes);
    append(out.shape().data(), other_shape_, shape_bytes);
    append(out.shape().data(), out_shape_, shape_bytes);
    append(input_strides.data(), input_strides_, stride_bytes);
    append(other_strides.data(), other_strides_, stride_bytes);
    append(out.strides().data(), out_strides_, stride_bytes);
    if (Backend::Memcpy(data, host.data(), host.size(), Backend::kMemcpyHostToDevice) != Backend::kSuccess)
      throw std::runtime_error(KernelPolicy::metadata_error);
    metadata_.publish();
  }

  bool empty() const { return elements_ == 0; }

  template <class... Attributes>
  void run(typename Backend::Stream stream, const void *input, const void *other,
           void *out, Attributes... attrs) const {
    if (empty())
      return;
    metadata_.validate(stream);
    Metadata::check_launch();
    DispatchFunc<AllTypes, AllCudaBlockSizes>(
        {static_cast<int64_t>(dtype_), block_size_},
        [&](auto tag) {
          using Storage = TypeMapType<device, ListGet<0>(tag)>;
          constexpr int size = ListGet<1>(tag);
          const dim3 block(std::min(static_cast<Tensor::Size>(block_size_), elements_));
          const dim3 grid(utils::CeilDiv(elements_, block.x));
          KernelPolicy::template launch<device, Storage, size>(grid, block, stream,
              static_cast<Storage *>(out), static_cast<const Storage *>(input),
              static_cast<const Storage *>(other), out_shape_, input_shape_, other_shape_,
              out_strides_, input_strides_, other_strides_, elements_, rank_, out_contiguous_,
              input_contiguous_, other_contiguous_, attrs...);
        },
        KernelPolicy::dispatch_name);
    Metadata::check_launch();
  }

private:
  static Tensor::Strides broadcast_strides(const Tensor &input, const Tensor &out) {
    Tensor::Strides strides(out.ndim(), 0);
    const auto leading = out.ndim() - input.ndim();
    for (Tensor::Size axis = 0; axis < input.ndim(); ++axis)
      strides[leading + axis] = input.size(axis) == 1 ? 0 : input.stride(axis);
    return strides;
  }

  const int block_size_ = RuntimeUtils<device>::GetOptimalBlockSize();
  Tensor::Size elements_, rank_;
  DataType dtype_;
  bool input_contiguous_, other_contiguous_, out_contiguous_;
  Metadata metadata_;
  Tensor::Size *input_shape_ = nullptr, *other_shape_ = nullptr, *out_shape_ = nullptr;
  Tensor::Stride *input_strides_ = nullptr, *other_strides_ = nullptr, *out_strides_ = nullptr;
};

} // namespace infini::ops::cuda_style
