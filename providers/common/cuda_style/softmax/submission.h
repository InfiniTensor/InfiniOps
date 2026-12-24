#pragma once

#include "domain.h"
#include "../metadata.h"

#include "common/generic_utils.h"
#include "dispatcher.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/ops/softmax_infinilm/kernel.cuh"
#include "native/cuda/runtime_utils.h"

#include <algorithm>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace infini::ops::cuda_style {

// The common deployment path is a contiguous reduction over the last axis.
// Keep this path free of descriptor allocation and host-to-device metadata
// traffic.  The generic strided kernel remains the fallback for every other
// legal layout, so this is a layout property rather than a provider special
// case.
template <unsigned int block_size, Device::Type kDev, typename T>
__global__ void SoftmaxContiguousKernel(T *out, const T *input,
                                        Tensor::Size row_count,
                                        Tensor::Size dim_size) {
  const Tensor::Size row = static_cast<Tensor::Size>(blockIdx.x) +
                           static_cast<Tensor::Size>(blockIdx.y) * gridDim.x;
  if (row >= row_count) return;
  const auto base = row * dim_size;

  float thread_max = -FLT_MAX;
  for (Tensor::Size i = threadIdx.x; i < dim_size; i += block_size) {
    const float value = Caster<kDev>::template Cast<float>(input[base + i]);
    thread_max = thread_max > value ? thread_max : value;
  }
  const float block_max = BlockMax<block_size>(thread_max);
  __shared__ float max_value;
  if (threadIdx.x == 0) max_value = block_max;
  __syncthreads();

  float thread_sum = 0.0f;
  for (Tensor::Size i = threadIdx.x; i < dim_size; i += block_size) {
    const float value = Caster<kDev>::template Cast<float>(input[base + i]);
    const float exp_value = expf(value - max_value);
    thread_sum += exp_value;
    out[base + i] = Caster<kDev>::template Cast<T>(exp_value);
  }
  const float block_sum = BlockSum<block_size>(thread_sum);
  __shared__ float sum_value;
  if (threadIdx.x == 0) sum_value = block_sum;
  __syncthreads();

  for (Tensor::Size i = threadIdx.x; i < dim_size; i += block_size) {
    const float value = Caster<kDev>::template Cast<float>(out[base + i]);
    out[base + i] = Caster<kDev>::template Cast<T>(value / sum_value);
  }
}

template <class Backend, class Metadata = LocalMetadata<CudaDeviceBuffer<Backend>>,
          bool EnableContiguousKernel = false>
class SoftmaxSubmission {
  static constexpr auto device = Backend::kDeviceType;

public:
  SoftmaxSubmission(const Tensor &input, std::size_t axis, const Tensor &out)
      : axis_(axis), rank_(out.ndim()), width_(out.size(axis)),
        rows_(width_ ? out.numel() / width_ : 0), dtype_(out.dtype()),
        contiguous_last_axis_(EnableContiguousKernel && rank_ && axis + 1 == rank_ &&
                             input.IsContiguous() && out.IsContiguous()) {
    if (!rows_)
      return;
    if (contiguous_last_axis_)
      return;
    const auto shape_bytes = rank_ * sizeof(Tensor::Size);
    const auto stride_bytes = rank_ * sizeof(Tensor::Stride);
    std::vector<std::byte> host(shape_bytes + 2 * stride_bytes);
    auto *data = metadata_.Allocate(host.size());
    shape_ = reinterpret_cast<const Tensor::Size *>(data);
    input_strides_ = reinterpret_cast<const Tensor::Stride *>(data + shape_bytes);
    out_strides_ = reinterpret_cast<const Tensor::Stride *>(data + shape_bytes + stride_bytes);
    std::memcpy(host.data(), out.shape().data(), shape_bytes);
    std::memcpy(host.data() + shape_bytes, input.strides().data(), stride_bytes);
    std::memcpy(host.data() + shape_bytes + stride_bytes, out.strides().data(), stride_bytes);
    if (Backend::Memcpy(data, host.data(), host.size(), Backend::kMemcpyHostToDevice) != Backend::kSuccess)
      throw std::runtime_error("CudaSoftmax metadata copy failed");
    metadata_.publish();
  }

  const Metadata &metadata() const { return metadata_; }

  void run(typename Backend::Stream stream, const Tensor &input, const Tensor &out) const {
    if (!rows_)
      return;
    metadata_.validate(stream);
    metadata_.check_launch();
    const auto grid_x = static_cast<unsigned>(std::min(rows_, softmax_grid_extent));
    const auto grid_y = static_cast<unsigned>(utils::CeilDiv(rows_, static_cast<Tensor::Size>(grid_x)));
    DispatchFunc<AllFloatTypes, List<128, 256, 512, 1024>>(
        {static_cast<std::int64_t>(dtype_), block_size_},
        [&](auto tag) {
          using Storage = TypeMapType<device, ListGet<0>(tag)>;
          constexpr int block = ListGet<1>(tag);
          if (contiguous_last_axis_) {
            SoftmaxContiguousKernel<block, device, Storage><<<dim3(grid_x, grid_y), block, 0, stream>>>(
                static_cast<Storage *>(const_cast<void *>(out.data())),
                static_cast<const Storage *>(input.data()), rows_, width_);
          } else {
            SoftmaxInfinilmKernel<block, device, Storage><<<dim3(grid_x, grid_y), block, 0, stream>>>(
                static_cast<Storage *>(const_cast<void *>(out.data())),
                static_cast<const Storage *>(input.data()), shape_, out_strides_, input_strides_,
                rows_, width_, rank_, axis_);
          }
        },
        "CudaSoftmax::operator()");
    metadata_.check_launch();
  }

private:
  const int block_size_ = std::min(RuntimeUtils<device>::GetOptimalBlockSize(), 1024);
  std::size_t axis_, rank_, width_, rows_;
  DataType dtype_;
  bool contiguous_last_axis_ = false;
  Metadata metadata_;
  const Tensor::Size *shape_ = nullptr;
  const Tensor::Stride *input_strides_ = nullptr, *out_strides_ = nullptr;
};

} // namespace infini::ops::cuda_style
