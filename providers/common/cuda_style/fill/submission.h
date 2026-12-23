#pragma once

#include <infini/ops/runtime.h>

#include "common/generic_utils.h"
#include "dispatcher.h"
#include "native/cuda/device_buffer.h"
#include "../metadata.h"
#include "../pointwise_layout.h"
#include "native/cuda/ops/fill/kernel.cuh"
#include "native/cuda/runtime_utils.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace infini::ops::cuda_style {

template <Device::Type device, class T>
__global__ void typed_fill_kernel(T *out, const Tensor::Size *shape,
                                  const Tensor::Stride *strides,
                                  Tensor::Size elements, Tensor::Size rank,
                                  bool contiguous, double value) {
  const auto index = static_cast<Tensor::Size>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < elements) {
    const auto offset = contiguous ? index : IndexToOffset(index, rank, shape, strides);
    out[offset] = static_cast<T>(value);
  }
}

template <Device::Type device, class T, bool Direct>
__global__ void strided_fill(T *out, PointwiseLayout<1> layout,
                             Tensor::Size elements, Tensor::Size rank, double value) {
  const auto i = static_cast<Tensor::Size>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elements) return;
  Tensor::Size offsets[1]{};
  layout.offsets(i, rank, offsets);
  const auto offset = offsets[0];
  if constexpr (Direct && std::is_integral_v<T>)
    out[offset] = static_cast<T>(value);
  else
    out[offset] = Caster<device>::template Cast<T>(value);
}

// Legacy Fill uses its frozen caster. Typed Fill validates the integer domain
// before submission and converts the original double directly.
template <class Backend, bool DirectIntegerConversion = false,
          class Metadata = LocalMetadata<CudaDeviceBuffer<Backend>>, bool Inline = false> class FillSubmission {
  static constexpr auto device = Backend::kDeviceType;

public:
  explicit FillSubmission(const Tensor &out)
      : block_size_(std::min(RuntimeUtils<device>::GetOptimalBlockSize(), 1024)),
        elements_(out.numel()), rank_(out.ndim()), dtype_(out.dtype()),
        contiguous_(out.IsContiguous()) {
    if (!elements_ || contiguous_)
      return;
    if (Inline && layout_.fits(out)) {
      layout_.assign(out);
      return;
    }
    const auto shape_bytes = rank_ * sizeof(Tensor::Size);
    const auto stride_bytes = rank_ * sizeof(Tensor::Stride);
    std::vector<std::byte> host(shape_bytes + stride_bytes);
    auto *data = metadata_.Allocate(host.size());
    std::memcpy(host.data(), out.shape().data(), shape_bytes);
    std::memcpy(host.data() + shape_bytes, out.strides().data(), stride_bytes);
    if (Backend::Memcpy(data, host.data(), host.size(), Backend::kMemcpyHostToDevice) != Backend::kSuccess)
      throw std::runtime_error("CudaFill metadata copy failed");
    metadata_.publish();
    shape_ = reinterpret_cast<const Tensor::Size *>(data);
    strides_ = reinterpret_cast<const Tensor::Stride *>(data + shape_bytes);
  }

  void run(typename Backend::Stream stream, const Tensor &out, double value) const {
    if (!elements_)
      return;
    metadata_.validate(stream);
    Metadata::check_launch();
    const dim3 block(std::min(static_cast<Tensor::Size>(block_size_), elements_));
    const dim3 grid(utils::CeilDiv(elements_, block.x));
    DispatchFunc<AllTypes, List<128, 256, 512, 1024>>(
        {static_cast<std::int64_t>(dtype_), block_size_},
        [&](auto tag) {
          using T = TypeMapType<device, ListGet<0>(tag)>;
          constexpr auto block_size = ListGet<1>(tag);
          auto *data = static_cast<T *>(const_cast<void *>(out.data()));
          if (Inline && layout_.shape[0]) {
            strided_fill<device, T, DirectIntegerConversion><<<grid, block, 0, stream>>>(
                data, layout_, elements_, rank_, value);
            return;
          }
          if constexpr (DirectIntegerConversion && std::is_integral_v<T>) {
            typed_fill_kernel<device, T><<<grid, block, 0, stream>>>(
                data, shape_, strides_, elements_, rank_, contiguous_, value);
          } else {
            FillKernel<device, T, block_size><<<grid, block, 0, stream>>>(
                data, shape_, strides_, elements_, rank_, contiguous_, value);
          }
        },
        "CudaFill::operator()");
    Metadata::check_launch();
  }

private:
  int block_size_;
  Tensor::Size elements_, rank_;
  DataType dtype_;
  bool contiguous_;
  PointwiseLayout<1> layout_;
  Metadata metadata_;
  const Tensor::Size *shape_ = nullptr;
  const Tensor::Stride *strides_ = nullptr;
};

} // namespace infini::ops::cuda_style
