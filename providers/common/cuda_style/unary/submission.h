#pragma once

#include <infini/ops/runtime.h>

#include "common/generic_utils.h"
#include "dispatcher.h"
#include "native/cuda/device_buffer.h"
#include "../pointwise_layout.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace infini::ops::cuda_style {

struct NoInlineLayout {};

template <Device::Type device, class T, class Op>
__global__ void strided_unary(T *out, const T *input, PointwiseLayout<2> layout,
                              Tensor::Size elements, Tensor::Size rank, Op op) {
  const auto i = static_cast<Tensor::Size>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elements) return;
  Tensor::Size offsets[2]{};
  layout.offsets(i, rank, offsets);
  out[offsets[0]] = op.template apply<device>(input[offsets[1]]);
}

template <class Backend, class Kernel, class StorageTypes = AllFloatTypes, bool Inline = false>
class UnarySubmission {
  static constexpr auto device = Backend::kDeviceType;

public:
  UnarySubmission(const Tensor &input, const Tensor &out)
      : elements_(out.numel()), rank_(out.ndim()), dtype_(out.dtype()),
        input_contiguous_(input.IsContiguous()), out_contiguous_(out.IsContiguous()) {
    if (!elements_ || !rank_ || (input_contiguous_ && out_contiguous_))
      return;

    if constexpr (Inline) {
      if (layout_.fits(out) && input.shape() == out.shape()) {
        layout_.assign(out, &input);
        return;
      }
    }
    const auto shape_bytes = rank_ * sizeof(Tensor::Size);
    const auto stride_bytes = rank_ * sizeof(Tensor::Stride);
    std::vector<std::byte> host(2 * (shape_bytes + stride_bytes));
    auto *data = metadata_.Allocate(host.size());
    input_shape_ = reinterpret_cast<const Tensor::Size *>(data);
    out_shape_ = reinterpret_cast<const Tensor::Size *>(data + shape_bytes);
    input_strides_ = reinterpret_cast<const Tensor::Stride *>(data + 2 * shape_bytes);
    out_strides_ = reinterpret_cast<const Tensor::Stride *>(data + 2 * shape_bytes + stride_bytes);
    std::memcpy(host.data(), input.shape().data(), shape_bytes);
    std::memcpy(host.data() + shape_bytes, out.shape().data(), shape_bytes);
    std::memcpy(host.data() + 2 * shape_bytes, input.strides().data(), stride_bytes);
    std::memcpy(host.data() + 2 * shape_bytes + stride_bytes, out.strides().data(), stride_bytes);
    if (Backend::Memcpy(data, host.data(), host.size(), Backend::kMemcpyHostToDevice) != Backend::kSuccess)
      throw std::runtime_error(Kernel::metadata_error);
  }

  void run(typename Backend::Stream stream, const Tensor &input, const Tensor &out,
           const Kernel &kernel = {}) const {
    if (!elements_)
      return;
    const dim3 block(std::min(static_cast<Tensor::Size>(block_size_), elements_));
    const dim3 grid(utils::CeilDiv(elements_, block.x));
    DispatchFunc<StorageTypes, typename Kernel::BlockSizes>(
        {static_cast<std::int64_t>(dtype_), block_size_},
        [&](auto tag) {
          using Storage = TypeMapType<device, ListGet<0>(tag)>;
          constexpr int block_size = ListGet<1>(tag);
          if constexpr (Inline) {
            if (layout_.shape[0]) {
              strided_unary<device><<<grid, block, 0, stream>>>(
                  static_cast<Storage *>(const_cast<void *>(out.data())),
                  static_cast<const Storage *>(input.data()), layout_, elements_, rank_, kernel);
              return;
            }
          }
          kernel.template launch<device, Storage, block_size>(
              grid, block, stream, static_cast<Storage *>(const_cast<void *>(out.data())),
              static_cast<const Storage *>(input.data()), out_shape_, input_shape_,
              out_strides_, input_strides_, elements_, rank_, out_contiguous_, input_contiguous_);
        },
        Kernel::dispatch_name);
  }

private:
  const int block_size_ = Kernel::template block_size<device>();
  Tensor::Size elements_, rank_;
  DataType dtype_;
  bool input_contiguous_, out_contiguous_;
  std::conditional_t<Inline, PointwiseLayout<2>, NoInlineLayout> layout_;
  CudaDeviceBuffer<Backend> metadata_;
  const Tensor::Size *input_shape_ = nullptr, *out_shape_ = nullptr;
  const Tensor::Stride *input_strides_ = nullptr, *out_strides_ = nullptr;
};

} // namespace infini::ops::cuda_style
