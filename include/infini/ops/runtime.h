#pragma once
#include <infini/ops/export.h>
#include <infini/rt.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace infini::rt {
class Allocator;
}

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

namespace detail {
// Named target so the legacy, writable Context can reject a stale RT
// allocator without adding a field to the raw provider ABI.
struct StreamWorkspace {
  Device device;
  void *stream;
  std::shared_ptr<rt::Allocator> allocator;
  std::uint64_t generation = 0;
  WorkspaceLease operator()(std::size_t bytes) const;
};
} // namespace detail

struct Context {
  explicit Context(Device device) : device(device) {}
  Device device;
  void *stream = nullptr;
  void *workspace = nullptr;
  std::size_t workspace_size_in_bytes = 0;
  std::function<WorkspaceLease(std::size_t)> acquire_workspace;

  void validate_binding() const {
    if (auto *source = acquire_workspace.target<detail::StreamWorkspace>())
      if (source->device != device || source->stream != stream)
        throw std::invalid_argument("rebind the RT client when changing the device or stream");
  }

  // Temporary scratch, distinct from a plan's fixed workspace. The lease must
  // cover every submission using the address, including partial execution.
  WorkspaceLease lease(std::size_t bytes, std::size_t alignment = 1) const {
    if (!bytes) return {};
    if (!acquire_workspace || !alignment || (alignment & (alignment - 1)))
      throw std::invalid_argument("missing workspace source or invalid alignment");
    validate_binding();
    auto result = acquire_workspace(bytes);
    if (!result.data || result.size_in_bytes < bytes ||
        reinterpret_cast<std::uintptr_t>(result.data.get()) % alignment)
      throw std::invalid_argument("workspace allocator returned short or misaligned lease");
    return result;
  }
};

// One non-reentrant plan, one stream-ordered scratch slot. Use only for
// execution-time queries in eager providers. No allocation on a warm hit.
class PlanScratch {
  WorkspaceLease lease_;
  std::uint64_t generation_ = 0;

public:
  PlanScratch() = default;
  PlanScratch(const PlanScratch &) = delete;
  PlanScratch &operator=(const PlanScratch &) = delete;

  // False lets unbound callers keep their original backend allocator.
  bool bind(const Context &ctx, std::size_t bytes, std::size_t alignment = 1) {
    auto *source = ctx.acquire_workspace.target<detail::StreamWorkspace>();
    if (!source || !source->generation) return false;
    ctx.validate_binding();
    if (!alignment || (alignment & (alignment - 1)))
      throw std::invalid_argument("invalid scratch alignment");
    if (generation_ != source->generation || lease_.size_in_bytes < bytes ||
        reinterpret_cast<std::uintptr_t>(lease_.data.get()) % alignment) {
      // Release the old lease first so resizing does not require double quota.
      lease_ = {};
      lease_ = ctx.lease(bytes, alignment);
      generation_ = source->generation;
    }
    return true;
  }
  void *data() const { return lease_.data.get(); }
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
