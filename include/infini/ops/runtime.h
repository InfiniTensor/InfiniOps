#pragma once
#include <infini/ops/export.h>
#include <infini/rt.h>

#include <array>
#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace infini::ops {
// These are the pinned InfiniRT types, not a second tensor implementation.
using Tensor = infini::rt::TensorView;
using Device = infini::rt::Device;
using DataType = infini::rt::DataType;

struct Support {
  bool supported;
  std::string reason;
  explicit operator bool() const { return supported; }
  static Support Yes() { return {true, {}}; }
  static Support No(std::string reason) { return {false, std::move(reason)}; }
};

struct WorkspaceLease {
  // The host allocator owns stream-ordered release for asynchronous devices.
  std::shared_ptr<void> data;
  std::size_t size_in_bytes = 0;
};

struct Context {
  explicit Context(Device device) : device(device) {}
  Device device;
  void *stream = nullptr;
  void *workspace = nullptr;
  std::size_t workspace_size_in_bytes = 0;
  std::function<WorkspaceLease(std::size_t)> acquire_workspace;
};

struct Policy {
  // Empty permits the assembly's qualified preference, otherwise its fixed default.
  std::string provider_id;
};

struct TensorMetadata {
  std::vector<std::size_t> shape;
  std::vector<std::ptrdiff_t> strides;
  DataType dtype;
  Device device;
  INFINIOPS_API explicit TensorMetadata(const Tensor &tensor);
  bool operator==(const TensorMetadata &rhs) const {
    return shape == rhs.shape && strides == rhs.strides && dtype == rhs.dtype &&
           device == rhs.device;
  }
};

namespace detail {
// TensorView stores shape and strides independently. Check before indexing
// either view by the other's rank, including inside IsContiguous().
INFINIOPS_INTERNAL inline bool has_matching_strides(const Tensor &tensor) {
  return tensor.ndim() == tensor.strides().size();
}

INFINIOPS_API Support validate_binary_broadcast_f32(
    const Context &, const Tensor &, const Tensor &, const Tensor &,
    double alpha, bool require_storage);
INFINIOPS_API std::size_t broadcast_offset(const Tensor &, const Tensor &out,
                                           std::size_t linear_index);
INFINIOPS_API std::size_t strided_offset(const Tensor &,
                                         std::size_t linear_index);
} // namespace detail
} // namespace infini::ops
