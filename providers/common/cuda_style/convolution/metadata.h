#pragma once

#include <infini/ops/runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>

namespace infini::ops::cuda_style {
struct ConvolutionMetadata {
  const Tensor::Size *input_shape, *weight_shape, *out_shape;
  const Tensor::Stride *input_strides, *weight_strides, *out_strides, *bias_stride;
  const std::int64_t *padding, *stride, *dilation;
};

template <class Upload>
ConvolutionMetadata stage_convolution_metadata(
    const Tensor &input, const Tensor &weight, const std::optional<Tensor> &bias,
    const Tensor &out, const std::vector<std::int64_t> &stride,
    const std::vector<std::int64_t> &padding, const std::vector<std::int64_t> &dilation,
    Upload upload) {
  constexpr std::size_t max_rank = 5, max_spatial_rank = 3;
  std::array<std::byte, 3 * max_rank * sizeof(Tensor::Size) +
                            (3 * max_rank + 1) * sizeof(Tensor::Stride) +
                            3 * max_spatial_rank * sizeof(std::int64_t)> host;
  const auto rank = input.ndim();
  const auto spatial = rank - 2;
  std::size_t offset = 0;
  const auto append = [&](const auto *data, std::size_t bytes) {
    const auto start = offset;
    std::memcpy(host.data() + start, data, bytes);
    offset += bytes;
    return start;
  };
  const auto shape_bytes = rank * sizeof(Tensor::Size);
  const auto stride_bytes = rank * sizeof(Tensor::Stride);
  const auto axis_bytes = spatial * sizeof(std::int64_t);
  const auto input_shape = append(input.shape().data(), shape_bytes);
  const auto weight_shape = append(weight.shape().data(), shape_bytes);
  const auto out_shape = append(out.shape().data(), shape_bytes);
  const auto input_strides = append(input.strides().data(), stride_bytes);
  const auto weight_strides = append(weight.strides().data(), stride_bytes);
  const auto out_strides = append(out.strides().data(), stride_bytes);
  const Tensor::Stride bias_stride = bias ? bias->stride(0) : 0;
  const auto bias_offset = append(&bias_stride, sizeof(bias_stride));
  const auto padding_offset = append(padding.data(), axis_bytes);
  const auto stride_offset = append(stride.data(), axis_bytes);
  const auto dilation_offset = append(dilation.data(), axis_bytes);
  const auto *db = upload(host.data(), offset);
  return {reinterpret_cast<const Tensor::Size *>(db + input_shape),
          reinterpret_cast<const Tensor::Size *>(db + weight_shape),
          reinterpret_cast<const Tensor::Size *>(db + out_shape),
          reinterpret_cast<const Tensor::Stride *>(db + input_strides),
          reinterpret_cast<const Tensor::Stride *>(db + weight_strides),
          reinterpret_cast<const Tensor::Stride *>(db + out_strides),
          reinterpret_cast<const Tensor::Stride *>(db + bias_offset),
          reinterpret_cast<const std::int64_t *>(db + padding_offset),
          reinterpret_cast<const std::int64_t *>(db + stride_offset),
          reinterpret_cast<const std::int64_t *>(db + dilation_offset)};
}
} // namespace infini::ops::cuda_style
