#pragma once

#include <infini/ops/runtime.h>

#include "common/generic_utils.h"
#include "dispatcher.h"
#include "native/cuda/ops/copy/kernel.cuh"
#include "native/cuda/runtime_utils.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace infini::ops::cuda_style {

template <class Backend, class Metadata> class CopySubmission {
  static constexpr auto device = Backend::kDeviceType;

public:
  CopySubmission(const Tensor &input, const Tensor &out)
      : CopySubmission(out, broadcast_strides(input, out),
                       input.shape() == out.shape() && input.IsContiguous()) {}

  CopySubmission(const Tensor &out, const Tensor::Strides &input_strides,
                 bool input_contiguous)
      : elements_(out.numel()), rank_(out.ndim()), dtype_(out.dtype()),
        input_contiguous_(input_contiguous), out_contiguous_(out.IsContiguous()) {
    if (!elements_ || (input_contiguous_ && out_contiguous_))
      return;

    const auto shape_bytes = rank_ * sizeof(Tensor::Size);
    const auto stride_bytes = rank_ * sizeof(Tensor::Stride);
    std::vector<std::byte> bytes(2 * (shape_bytes + stride_bytes));
    std::memcpy(bytes.data(), out.shape().data(), shape_bytes);
    std::memcpy(bytes.data() + shape_bytes, out.shape().data(), shape_bytes);
    std::memcpy(bytes.data() + 2 * shape_bytes, input_strides.data(), stride_bytes);
    std::memcpy(bytes.data() + 2 * shape_bytes + stride_bytes, out.strides().data(),
                stride_bytes);
    auto *data = metadata_.upload(bytes);
    input_shape_ = reinterpret_cast<const Tensor::Size *>(data);
    out_shape_ = reinterpret_cast<const Tensor::Size *>(data + shape_bytes);
    input_strides_ = reinterpret_cast<const Tensor::Stride *>(data + 2 * shape_bytes);
    out_strides_ = reinterpret_cast<const Tensor::Stride *>(data + 2 * shape_bytes + stride_bytes);
  }

  void run(typename Backend::Stream stream, const Tensor &input, const Tensor &out) const {
    if (!elements_ || (input.data() == out.data() && input.shape() == out.shape() &&
                       input.strides() == out.strides()))
      return;
    const dim3 block(std::min(static_cast<Tensor::Size>(block_size_), elements_));
    const dim3 grid(utils::CeilDiv(elements_, block.x));
    DispatchFunc<AllTypes, List<128, 256, 512, 1024>>(
        {static_cast<int64_t>(dtype_), block_size_},
        [&](auto tag) {
          using Storage = TypeMapType<device, ListGet<0>(tag)>;
          constexpr int size = ListGet<1>(tag);
          CopyKernel<Storage, size><<<grid, block, 0, stream>>>(
              static_cast<Storage *>(const_cast<void *>(out.data())),
              static_cast<const Storage *>(input.data()), out_shape_, input_shape_,
              out_strides_, input_strides_, elements_, rank_, out_contiguous_, input_contiguous_);
        },
        "CudaCopy::operator()");
  }

private:
  static Tensor::Strides broadcast_strides(const Tensor &input, const Tensor &out) {
    Tensor::Strides strides(out.ndim(), 0);
    const auto leading = out.ndim() - input.ndim();
    for (Tensor::Size i = 0; i < input.ndim(); ++i)
      strides[leading + i] = input.size(i) == 1 ? 0 : input.stride(i);
    return strides;
  }

  const int block_size_ = std::min(RuntimeUtils<device>::GetOptimalBlockSize(), 1024);
  Tensor::Size elements_, rank_;
  DataType dtype_;
  bool input_contiguous_, out_contiguous_;
  Metadata metadata_;
  const Tensor::Size *input_shape_ = nullptr, *out_shape_ = nullptr;
  const Tensor::Stride *input_strides_ = nullptr, *out_strides_ = nullptr;
};

} // namespace infini::ops::cuda_style
