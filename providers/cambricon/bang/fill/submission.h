#pragma once

#include "launch.h"
#include "../common/rows.h"
#include <infini/ops/runtime.h>

#include <cstdlib>
#include <iostream>
#include <limits>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace infini::ops::cambricon::fill {
inline bool supports_dtype(DataType dtype) {
  return (dtype >= DataType::kInt8 && dtype <= DataType::kFloat32) || dtype == DataType::kFloat64;
}

struct FreeBuffer {
  void operator()(void *address) const noexcept { (void)cnrtFree(address); }
};

template <bool Strict> class Submission {
public:
  Submission(const Tensor &out, const Tensor::Shape &shape,
             const Tensor::Strides &strides)
      : shape_(shape), strides_(strides), dtype_(out.dtype()),
        elements_(out.numel()), contiguous_(out.IsContiguous()) {
    if constexpr (Strict) {
      if (shape_.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("Cambricon Fill rank is too large");
      if (!elements_)
        return;
    }
    [[maybe_unused]] const auto clusters =
        cnrtDeviceGetAttribute(&cluster_count_, cnrtAttrClusterCount, out.device().index());
    [[maybe_unused]] const auto cores =
        cnrtDeviceGetAttribute(&core_per_cluster_, cnrtAttrMcorePerCluster, out.device().index());
    if constexpr (Strict) {
      if (clusters != cnrtSuccess || cores != cnrtSuccess)
        throw std::runtime_error("Cambricon Fill could not query launch configuration");
    } else {
      void *address = nullptr;
      CNRT_CHECK(cnrtMalloc(&address, workspace_size_in_bytes()));
      default_workspace_.reset(address);
    }
  }

  std::size_t workspace_size_in_bytes() const {
    return sizeof(std::uint64_t) +
           layout_rank() * (sizeof(std::size_t) + sizeof(std::ptrdiff_t));
  }

  void run(void *stream, void *workspace, const void *device_value,
           double host_value, void *out) const {
    if (!elements_)
      return;
    const auto queue = static_cast<cnrtQueue_t>(stream);
    if constexpr (!Strict)
      if (!workspace)
        workspace = default_workspace_.get();

    switch (dtype_) {
    case DataType::kFloat16:
      return submit<infini::rt::Float16>(workspace, queue, device_value, host_value, out);
    case DataType::kBFloat16:
      return submit<infini::rt::BFloat16>(workspace, queue, device_value, host_value, out);
    case DataType::kFloat64:
      return submit_raw<double>(workspace, queue, device_value, host_value, out);
    case DataType::kFloat32:
      return submit<float>(workspace, queue, device_value, host_value, out);
    case DataType::kInt8:
      return submit<std::int8_t>(workspace, queue, device_value, host_value, out);
    case DataType::kInt16:
      return submit<std::int16_t>(workspace, queue, device_value, host_value, out);
    case DataType::kInt32:
      return submit<std::int32_t>(workspace, queue, device_value, host_value, out);
    case DataType::kInt64:
      return submit_raw<std::int64_t>(workspace, queue, device_value, host_value, out);
    case DataType::kUInt8:
      return submit<std::uint8_t>(workspace, queue, device_value, host_value, out);
    case DataType::kUInt16:
      return submit<std::uint16_t>(workspace, queue, device_value, host_value, out);
    case DataType::kUInt32:
      return submit<std::uint32_t>(workspace, queue, device_value, host_value, out);
    case DataType::kUInt64:
      return submit_raw<std::uint64_t>(workspace, queue, device_value, host_value, out);
    default:
      if constexpr (Strict) {
        throw std::invalid_argument("Cambricon Fill dtype is unsupported");
      } else {
        std::cerr << "dispatch error (void): value " << static_cast<int>(dtype_)
                  << " not supported in the context: CambriconFill::operator()\n";
        std::abort();
      }
    }
  }

private:
  bool row_layout() const {
    return Strict && !contiguous_ && shape_.size() == 2 && strides_[1] == 1 &&
           dtype_ != DataType::kInt64 && dtype_ != DataType::kUInt64 && dtype_ != DataType::kFloat64;
  }
  int layout_rank() const {
    return (Strict && contiguous_) || row_layout() ? 0 : static_cast<int>(shape_.size());
  }

  template <class T>
  void submit(void *workspace, cnrtQueue_t queue, const void *device_value,
              double host_value, void *out) const {
    if constexpr (Strict) {
      if (row_layout()) {
        const cnrtDim3_t grid{static_cast<unsigned>(core_per_cluster_),
                              static_cast<unsigned>(cluster_count_), 1};
        return fill_rows<T>(queue, grid, {shape_[0], shape_[1], strides_[0], 0, 0},
                            device_value, host_value, out);
      }
    }
    FillUnion(workspace, queue, core_per_cluster_, cluster_count_,
              static_cast<const T *>(device_value), host_value,
              static_cast<T *>(out), shape_.data(), strides_.data(),
              elements_, layout_rank(), contiguous_);
  }

  template <class T>
  void submit_raw(void *workspace, cnrtQueue_t queue, const void *device_value,
                  double host_value, void *out) const {
    if (!device_value) {
      const cnrtDim3_t grid{static_cast<unsigned>(core_per_cluster_),
                            static_cast<unsigned>(cluster_count_), 1};
      const auto scalar = static_cast<T>(host_value);
      std::uint64_t bits;
      static_assert(sizeof(bits) == sizeof(scalar));
      std::memcpy(&bits, &scalar, sizeof(bits));
      return FillHost64(workspace, queue, grid, bits, out,
                        shape_.data(), strides_.data(), elements_, layout_rank(), contiguous_);
    }
    FillRaw64Union(workspace, queue, core_per_cluster_, cluster_count_,
                   device_value, out, shape_.data(), strides_.data(),
                   elements_, layout_rank(), contiguous_);
  }

  const Tensor::Shape &shape_;
  const Tensor::Strides &strides_;
  DataType dtype_;
  std::size_t elements_;
  bool contiguous_;
  int core_per_cluster_ = 0;
  int cluster_count_ = 0;
  std::unique_ptr<void, FreeBuffer> default_workspace_;
};
} // namespace infini::ops::cambricon::fill
