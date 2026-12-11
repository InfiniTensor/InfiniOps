#pragma once

#include "../../../common/cuda_style/convolution/metadata.h"

#include <array>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace infini::ops::metax {
template <class Backend> class LegacyConvolutionMetadata {
  struct Field { const void *data; std::size_t bytes; };

  template <class Range> static Field field(const Range &values) {
    return {values.data(), values.size() * sizeof(*values.data())};
  }

public:
  template <class Metadata> explicit LegacyConvolutionMetadata(const Metadata &m) {
    const auto axis_bytes = m.spatial_ndim * sizeof(std::int64_t);
    const Tensor::Stride bias_stride = m.has_bias ? m.bias_strides[0] : 0;
    const std::array<Field, 10> fields{{
        field(m.input_shape), field(m.weight_shape), field(m.out_shape),
        field(m.input_strides), field(m.weight_strides), field(m.out_strides),
        {&bias_stride, sizeof(bias_stride)}, {m.padding.data(), axis_bytes},
        {m.stride.data(), axis_bytes}, {m.dilation.data(), axis_bytes}}};
    std::array<std::size_t, fields.size()> offsets{};
    std::size_t total = 0;
    for (std::size_t i = 0; i < fields.size(); ++i) {
      offsets[i] = total;
      total += fields[i].bytes;
    }
    std::vector<std::byte> packed(total);
    for (std::size_t i = 0; i < fields.size(); ++i)
      if (fields[i].bytes)
        std::memcpy(packed.data() + offsets[i], fields[i].data, fields[i].bytes);
    if (Backend::Malloc(reinterpret_cast<void **>(&device_metadata_), total) !=
            Backend::kSuccess ||
        !device_metadata_) {
      if (device_metadata_)
        Backend::Free(device_metadata_);
      throw std::runtime_error("CudaConv failed to allocate device metadata");
    }
    if (Backend::Memcpy(device_metadata_, packed.data(), total, Backend::kMemcpyHostToDevice) !=
        Backend::kSuccess) {
      Backend::Free(device_metadata_);
      throw std::runtime_error("CudaConv failed to upload device metadata");
    }
    views_ = {reinterpret_cast<const Tensor::Size *>(device_metadata_ + offsets[0]),
              reinterpret_cast<const Tensor::Size *>(device_metadata_ + offsets[1]),
              reinterpret_cast<const Tensor::Size *>(device_metadata_ + offsets[2]),
              reinterpret_cast<const Tensor::Stride *>(device_metadata_ + offsets[3]),
              reinterpret_cast<const Tensor::Stride *>(device_metadata_ + offsets[4]),
              reinterpret_cast<const Tensor::Stride *>(device_metadata_ + offsets[5]),
              reinterpret_cast<const Tensor::Stride *>(device_metadata_ + offsets[6]),
              reinterpret_cast<const std::int64_t *>(device_metadata_ + offsets[7]),
              reinterpret_cast<const std::int64_t *>(device_metadata_ + offsets[8]),
              reinterpret_cast<const std::int64_t *>(device_metadata_ + offsets[9])};
  }

  ~LegacyConvolutionMetadata() { Backend::Free(device_metadata_); }
  LegacyConvolutionMetadata(const LegacyConvolutionMetadata &) = delete;
  LegacyConvolutionMetadata &operator=(const LegacyConvolutionMetadata &) = delete;
  const cuda_style::ConvolutionMetadata &views() const { return views_; }

private:
  std::byte *device_metadata_ = nullptr;
  cuda_style::ConvolutionMetadata views_{};
};
} // namespace infini::ops::metax
