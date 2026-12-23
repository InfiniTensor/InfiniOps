#pragma once

#include <common/maca_bfloat16.h>
#include <common/maca_fp16.h>

#include <infini/ops/rules/stateful_views_v1.h>

#include <climits>
#include <limits>

#include "context.h"

namespace infini::ops::metax_state {

inline bool contiguous_index(const std::optional<Tensor> &index) {
  return !index || index->IsContiguous();
}

template <class Args>
Support qualify_delta_layout(const Context &context, const Args &args, std::size_t requests) {
  const auto dimension = args.q.size(3);
  if (context.device.type() != Device::Type::kMetax ||
      (dimension != 64 && dimension != 128) || args.v.size(3) != dimension ||
      args.q.stride(3) != 1 || args.k.stride(3) != 1 ||
      args.v.stride(3) != 1 || args.out.stride(3) != 1 ||
      requests >= INT_MAX || args.v.size(2) > 65535 || args.q.size(2) > INT_MAX ||
      !contiguous_index(args.initial_state_indices) || !contiguous_index(args.final_state_indices))
    return Support::No("MetaX gated delta requires equal D64/128, contiguous inner data and indices, and a bounded grid");
  return Support::Yes();
}

inline void check_launch_limits(Device device, std::size_t requests, std::size_t heads,
                                std::size_t segments, std::size_t threads, std::size_t shared_bytes,
                                bool uses_logical_subgroups) {
  const auto attribute = [&](mcDeviceAttribute_t name) {
    int value = 0;
    const auto status = mcDeviceGetAttribute(&value, name, device.index());
    if (status != mcSuccess)
      throw std::runtime_error(mcGetErrorString(status));
    return static_cast<std::size_t>(value);
  };
  if (requests > attribute(mcDeviceAttributeMaxGridDimX) ||
      heads > attribute(mcDeviceAttributeMaxGridDimY) ||
      segments > attribute(mcDeviceAttributeMaxGridDimZ) ||
      threads > attribute(mcDeviceAttributeMaxThreadsPerBlock) ||
      shared_bytes > attribute(mcDeviceAttributeMaxSharedMemoryPerBlock))
    throw std::invalid_argument("MetaX gated delta exceeds native launch limits");
  if (uses_logical_subgroups) {
    const auto width = attribute(mcDeviceAttributeWarpSize);
    if (width != 32 && width != 64)
      throw std::invalid_argument("MetaX recurrent delta requires logical 32-lane groups");
  }
}

inline void check_submission(Device device, void *stream) {
  Context context(device);
  context.stream = stream;
  const auto live = qualify_context(context);
  if (!live)
    throw std::invalid_argument(live.reason);
}

inline void check_delta_error() {
  const auto status = mcPeekAtLastError();
  if (status != mcSuccess)
    throw std::runtime_error(mcGetErrorString(status));
}

inline bool int64_index(const std::optional<Tensor> &view) {
  return view && view->dtype() == DataType::kInt64;
}

template <class Views, class Strides>
void copy_strides(const Views &views, Strides &strides) {
  for (std::size_t i = 0; i < views.size(); ++i)
    if (views[i])
      for (std::size_t j = 0; j < views[i]->ndim(); ++j)
        strides[i][j] = views[i]->stride(j);
}

inline void *storage(const std::optional<Tensor> &view) {
  return view ? const_cast<void *>(view->data()) : nullptr;
}

template <class Do>
void dispatch_float(DataType dtype, const Do &run) {
  switch (dtype) {
    case DataType::kFloat32: run(float{}); break;
    case DataType::kFloat16: run(__half{}); break;
    case DataType::kBFloat16: run(__maca_bfloat16{}); break;
    default: throw std::logic_error("invalid prepared MetaX gated delta dtype");
  }
}

// A prepared chunk updates scratch while reading and writing these tensors.
// Reject overlapping leases before any device submission.
template <class Views>
void check_chunk_workspace(void *workspace, std::size_t available, std::size_t required,
                           const Views &views) {
  const auto scratch = reinterpret_cast<std::uintptr_t>(workspace);
  const auto max = std::numeric_limits<std::uintptr_t>::max();
  if (!scratch || scratch % alignof(float) || available < required || required > max - scratch)
    throw std::invalid_argument("MetaX chunk delta requires an aligned FP32 workspace");
  for (const auto &tensor : views) {
    if (!tensor || !tensor->numel())
      continue;
    std::size_t bytes = 0;
    const auto begin = reinterpret_cast<std::uintptr_t>(tensor->data());
    if (!rules::unary_detail::byte_span(*tensor, bytes) || bytes > max - begin ||
        (scratch < begin + bytes && begin < scratch + required))
      throw std::invalid_argument("MetaX chunk delta workspace overlaps tensor storage");
  }
}

} // namespace infini::ops::metax_state
